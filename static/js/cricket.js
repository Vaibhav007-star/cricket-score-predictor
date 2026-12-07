import { initCricketSurface } from '/static/js/cricket3d.js';

const themeToggle = document.getElementById('themeToggle');
themeToggle.addEventListener('click', () => {
  const html = document.documentElement;
  const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  themeToggle.textContent = next === 'dark' ? '☀ Light' : '🌙 Dark';
});

let trajChart = null;
let surface3d = null;

async function runPrediction() {
  const payload = {
    batting_team: document.getElementById('battingTeam').value,
    bowling_team: document.getElementById('bowlingTeam').value,
    venue: document.getElementById('venueSelect').value,
    current_score: Number(document.getElementById('currentScore').value),
    overs_completed: Number(document.getElementById('oversCompleted').value),
    wickets_lost: Number(document.getElementById('wicketsLost').value),
    last_5_runs: Number(document.getElementById('last5Runs').value),
  };

  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  document.getElementById('kpiPredScore').textContent = `${data.predicted_score} runs`;
  document.getElementById('kpiConfBand').textContent = `Range: ${data.band_low} – ${data.band_high}`;
  document.getElementById('kpiRates').textContent = `${data.current_run_rate} / ${data.projected_run_rate}`;
  document.getElementById('kpiResources').textContent = `${data.balls_left} balls · ${data.wickets_left} wkts left`;

  if (surface3d) {
    surface3d.updateBeacon(payload.overs_completed, payload.wickets_lost, data.predicted_score);
  }

  const labels = data.trajectory.map((t) => `Ov ${t.over}`);
  const vals = data.trajectory.map((t) => t.projected_score);
  if (!trajChart) {
    trajChart = new Chart(document.getElementById('trajectoryChart'), {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'Projected Score Trajectory',
            data: vals,
            borderColor: '#22c55e',
            backgroundColor: 'rgba(34, 197, 94, 0.16)',
            fill: true,
            tension: 0.3,
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: '#90a4ba' } } },
        scales: {
          x: { ticks: { color: '#90a4ba' }, grid: { display: false } },
          y: { ticks: { color: '#90a4ba' }, grid: { color: 'rgba(255,255,255,0.07)' } },
        },
      },
    });
  } else {
    trajChart.data.labels = labels;
    trajChart.data.datasets[0].data = vals;
    trajChart.update();
  }
}

document.getElementById('predictForm').addEventListener('submit', (e) => {
  e.preventDefault();
  runPrediction();
});

async function bootstrap() {
  const metrics = await (await fetch('/api/metrics')).json();

  surface3d = initCricketSurface({
    canvas: document.getElementById('cricket3dCanvas'),
    fallback: document.getElementById('cricket3dFallback'),
    surfacePoints: metrics.surface_3d,
  });

  const top8 = metrics.top_venues.slice(0, 8);
  new Chart(document.getElementById('venueBarChart'), {
    type: 'bar',
    data: {
      labels: top8.map((v) => v.venue.split(',')[0].slice(0, 18)),
      datasets: [
        {
          label: 'Avg 1st-Innings Total',
          data: top8.map((v) => v.avg_first_innings),
          backgroundColor: 'rgba(56, 189, 248, 0.72)',
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: '#90a4ba' } } },
      scales: {
        x: { ticks: { color: '#90a4ba' }, grid: { display: false } },
        y: { ticks: { color: '#90a4ba' }, grid: { color: 'rgba(255,255,255,0.07)' } },
      },
    },
  });

  await runPrediction();
}

bootstrap();
