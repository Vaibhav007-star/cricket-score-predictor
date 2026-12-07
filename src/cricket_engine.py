from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEAM_ALIAS = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}


def _normalize_team(name: str) -> str:
    s = str(name).strip()
    return TEAM_ALIAS.get(s, s)


def build_cricket_artifacts(project_root: Path) -> dict[str, Any]:
    raw_dir = project_root / "data" / "raw"
    matches_csv = raw_dir / "matches.csv"
    deliveries_csv = raw_dir / "deliveries.csv"
    if not matches_csv.exists() or not deliveries_csv.exists():
        raise FileNotFoundError("Missing IPL raw CSVs. Run scripts/fetch_data.py first.")

    proc_dir = project_root / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    matches = pd.read_csv(matches_csv, usecols=["id", "venue", "city", "season"])
    deliveries = pd.read_csv(
        deliveries_csv,
        usecols=["match_id", "inning", "batting_team", "bowling_team", "over", "ball", "total_runs", "is_wicket"],
    )

    first_inn = deliveries[deliveries["inning"] == 1].copy()
    first_inn["batting_team"] = first_inn["batting_team"].map(_normalize_team)
    first_inn["bowling_team"] = first_inn["bowling_team"].map(_normalize_team)

    # Keep consistent active IPL franchises
    team_counts = first_inn["batting_team"].value_counts()
    valid_teams = set(team_counts[team_counts >= 2500].index)
    first_inn = first_inn[
        first_inn["batting_team"].isin(valid_teams) & first_inn["bowling_team"].isin(valid_teams)
    ].copy()

    first_inn = first_inn.merge(matches, left_on="match_id", right_on="id", how="left")
    first_inn["venue"] = first_inn["venue"].fillna("Unknown Venue").astype(str)

    # Sort chronologically within each match
    first_inn = first_inn.sort_values(["match_id", "over", "ball"]).reset_index(drop=True)

    # Match totals (exclude rain-shortened / abandoned < 15 overs or < 80 runs)
    match_stats = first_inn.groupby("match_id", as_index=False).agg(
        final_score=("total_runs", "sum"),
        max_over=("over", "max"),
    )
    valid_matches = set(
        match_stats[(match_stats["max_over"] >= 15) & (match_stats["final_score"] >= 80)]["match_id"]
    )
    first_inn = first_inn[first_inn["match_id"].isin(valid_matches)].copy()
    first_inn = first_inn.merge(match_stats[["match_id", "final_score"]], on="match_id", how="left")

    # Cumulative state per match
    grp = first_inn.groupby("match_id", sort=False)
    first_inn["current_score"] = grp["total_runs"].cumsum()
    first_inn["wickets_fallen"] = grp["is_wicket"].cumsum()
    first_inn["wickets_left"] = (10 - first_inn["wickets_fallen"]).clip(0, 10)
    first_inn["balls_bowled"] = (first_inn["over"] * 6 + first_inn["ball"]).clip(1, 120)
    first_inn["balls_left"] = (120 - first_inn["balls_bowled"]).clip(0, 120)
    first_inn["crr"] = (first_inn["current_score"] * 6.0) / first_inn["balls_bowled"]

    # Last 5 overs (30 balls) rolling runs within each match
    first_inn["last_5_runs"] = (
        grp["total_runs"].rolling(window=30, min_periods=1).sum().reset_index(level=0, drop=True)
    )

    # Average over-by-over run curve for EDA visualization
    over_curve = (
        first_inn.groupby("over", as_index=False)
        .agg(avg_score=("current_score", "mean"), avg_wickets=("wickets_fallen", "mean"))
        .sort_values("over")
    )
    over_curve_list = [
        {
            "over": int(r["over"]) + 1,
            "avg_score": round(float(r["avg_score"]), 1),
            "avg_wickets": round(float(r["avg_wickets"]), 2),
        }
        for _, r in over_curve.iterrows()
        if int(r["over"]) < 20
    ]

    # Top venues EDA
    venue_stats = (
        first_inn.groupby(["match_id", "venue"], as_index=False)["final_score"]
        .first()
        .groupby("venue", as_index=False)
        .agg(matches=("match_id", "count"), avg_first_innings=("final_score", "mean"))
        .sort_values("matches", ascending=False)
    )
    top_venues_list = [
        {
            "venue": str(r["venue"]),
            "matches": int(r["matches"]),
            "avg_first_innings": round(float(r["avg_first_innings"]), 1),
        }
        for _, r in venue_stats.head(12).iterrows()
    ]

    # Train/test on states after powerplay (>= 5 overs bowled)
    model_df = first_inn[first_inn["over"] >= 5].copy()
    cat_cols = ["batting_team", "bowling_team", "venue"]
    num_cols = ["current_score", "balls_left", "wickets_left", "crr", "last_5_runs"]
    X = model_df[cat_cols + num_cols]
    y = model_df["final_score"].to_numpy(dtype=np.float64)
    groups = model_df["match_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    pre_dense = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    ridge_pipe = Pipeline([("prep", pre_dense), ("reg", Ridge(alpha=2.0))])
    ridge_pipe.fit(X_train, y_train)
    ridge_pred = ridge_pipe.predict(X_test)
    ridge_mae = float(mean_absolute_error(y_test, ridge_pred))
    ridge_rmse = float(np.sqrt(mean_squared_error(y_test, ridge_pred)))
    ridge_r2 = float(r2_score(y_test, ridge_pred))

    hgb_pipe = Pipeline(
        [
            ("prep", pre_dense),
            ("reg", HistGradientBoostingRegressor(max_iter=220, max_depth=6, learning_rate=0.06, random_state=42)),
        ]
    )
    hgb_pipe.fit(X_train, y_train)
    hgb_pred = hgb_pipe.predict(X_test)
    hgb_mae = float(mean_absolute_error(y_test, hgb_pred))
    hgb_rmse = float(np.sqrt(mean_squared_error(y_test, hgb_pred)))
    hgb_r2 = float(r2_score(y_test, hgb_pred))

    best_pipe = hgb_pipe if hgb_mae <= ridge_mae else ridge_pipe
    best_name = "HistGradientBoostingRegressor" if hgb_mae <= ridge_mae else "Ridge"
    best_mae = min(hgb_mae, ridge_mae)
    best_rmse = hgb_rmse if hgb_mae <= ridge_mae else ridge_rmse
    best_r2 = max(hgb_r2, ridge_r2)

    # Precompute 3D surface grid: Overs (5..19) x Wickets Lost (0..8) for a typical match state
    teams_sorted = sorted(valid_teams)
    venues_sorted = [v["venue"] for v in top_venues_list]
    surface_grid = []
    default_bat = teams_sorted[0]
    default_bowl = teams_sorted[1] if len(teams_sorted) > 1 else teams_sorted[0]
    default_venue = venues_sorted[0]
    for ov in range(5, 20):
        for w_lost in range(0, 9):
            balls_bowled = ov * 6
            balls_left = 120 - balls_bowled
            est_score = round(ov * 8.4 - w_lost * 1.6)
            est_crr = (est_score * 6.0) / balls_bowled
            row_df = pd.DataFrame(
                [
                    {
                        "batting_team": default_bat,
                        "bowling_team": default_bowl,
                        "venue": default_venue,
                        "current_score": est_score,
                        "balls_left": balls_left,
                        "wickets_left": 10 - w_lost,
                        "crr": est_crr,
                        "last_5_runs": 42.0,
                    }
                ]
            )
            pred = float(best_pipe.predict(row_df)[0])
            surface_grid.append({"over": ov, "wickets_lost": w_lost, "predicted_score": round(pred, 1)})

    metrics = {
        "dataset": "patrickb1912/ipl-complete-dataset-20082020",
        "total_matches": int(len(valid_matches)),
        "total_deliveries_modeled": int(len(model_df)),
        "test_matches": int(len(np.unique(groups[test_idx]))),
        "best_model": best_name,
        "mae": round(best_mae, 2),
        "rmse": round(best_rmse, 2),
        "r2": round(best_r2, 4),
        "ridge_baseline": {"mae": round(ridge_mae, 2), "rmse": round(ridge_rmse, 2), "r2": round(ridge_r2, 4)},
        "hgb_model": {"mae": round(hgb_mae, 2), "rmse": round(hgb_rmse, 2), "r2": round(hgb_r2, 4)},
        "teams": teams_sorted,
        "venues": sorted(first_inn["venue"].unique().tolist()),
        "top_venues": top_venues_list,
        "over_curve": over_curve_list,
        "surface_3d": surface_grid,
    }

    with (proc_dir / "cricket_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (proc_dir / "cricket_model.pkl").open("wb") as f:
        pickle.dump(best_pipe, f)

    print(
        f"Built Cricket Score Predictor: {len(valid_matches)} matches, {len(model_df):,} snapshots, "
        f"{best_name} MAE={best_mae:.2f} R2={best_r2:.4f}"
    )
    return metrics


class CricketPredictorService:
    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        proc_dir = project_root / "data" / "processed"
        if not (proc_dir / "cricket_metrics.json").exists():
            build_cricket_artifacts(project_root)

        self.metrics: dict[str, Any] = json.loads((proc_dir / "cricket_metrics.json").read_text(encoding="utf-8"))
        with (proc_dir / "cricket_model.pkl").open("rb") as f:
            self.model: Pipeline = pickle.load(f)

    def predict(
        self,
        batting_team: str,
        bowling_team: str,
        venue: str,
        current_score: int,
        overs_completed: float,
        wickets_lost: int,
        last_5_runs: int,
    ) -> dict[str, Any]:
        whole_overs = int(overs_completed)
        rem_balls = round((overs_completed - whole_overs) * 10)
        rem_balls = max(0, min(5, rem_balls))
        balls_bowled = max(1, min(119, whole_overs * 6 + rem_balls))
        balls_left = 120 - balls_bowled
        wickets_left = max(0, min(10, 10 - wickets_lost))
        crr = (current_score * 6.0) / balls_bowled

        row_df = pd.DataFrame(
            [
                {
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "venue": venue,
                    "current_score": current_score,
                    "balls_left": balls_left,
                    "wickets_left": wickets_left,
                    "crr": crr,
                    "last_5_runs": float(last_5_runs),
                }
            ]
        )
        raw_pred = float(self.model.predict(row_df)[0])
        predicted_final = max(current_score, round(raw_pred))
        mae = float(self.metrics["mae"])
        low_band = max(current_score, round(predicted_final - mae))
        high_band = round(predicted_final + mae)
        projected_rr = round((predicted_final * 6.0) / 120.0, 2)

        # Build over-by-over projected trajectory from current over to 20
        rem_runs = max(0, predicted_final - current_score)
        rem_overs = max(0.5, 20.0 - (balls_bowled / 6.0))
        trajectory = []
        for ov in range(max(1, whole_overs), 21):
            if ov <= whole_overs:
                sc = round(current_score * (ov / max(1, whole_overs)))
            else:
                frac = min(1.0, (ov - (balls_bowled / 6.0)) / rem_overs)
                # Slight death-over acceleration factor
                sc = round(current_score + rem_runs * (0.85 * frac + 0.15 * (frac ** 1.6)))
            trajectory.append({"over": ov, "projected_score": sc})

        return {
            "predicted_score": predicted_final,
            "band_low": low_band,
            "band_high": high_band,
            "current_run_rate": round(crr, 2),
            "projected_run_rate": projected_rr,
            "balls_left": balls_left,
            "wickets_left": wickets_left,
            "trajectory": trajectory,
        }


if __name__ == "__main__":
    build_cricket_artifacts(Path(__file__).resolve().parent.parent)
