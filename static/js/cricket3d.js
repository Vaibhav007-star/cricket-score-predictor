import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export function initCricketSurface({ canvas, fallback, surfacePoints }) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch (err) {
    fallback.classList.remove('hidden');
    return { updateBeacon: () => {} };
  }

  const wrap = canvas.parentElement;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(48, wrap.clientWidth / wrap.clientHeight, 0.1, 100);
  camera.position.set(2.3, 1.8, 2.3);

  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.autoRotate = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  controls.autoRotateSpeed = 0.4;

  const grid = new THREE.GridHelper(2.2, 10, 0x22c55e, 0x1b2b3d);
  grid.position.y = -0.6;
  scene.add(grid);

  // Build 3D bar/node lattice for Overs (5..19) x Wickets (0..8)
  const group = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({ vertexColors: false });
  surfacePoints.forEach((pt) => {
    const x = ((pt.over - 5) / 14 - 0.5) * 1.8;
    const z = (pt.wickets_lost / 8 - 0.5) * 1.6;
    const normScore = Math.max(0.08, Math.min(1.0, (pt.predicted_score - 110) / 110));
    const y = -0.6 + normScore * 1.15;

    const geo = new THREE.SphereGeometry(0.032, 10, 10);
    const col = new THREE.Color().setHSL(0.36 - (1 - normScore) * 0.25, 0.82, 0.52);
    const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: col }));
    mesh.position.set(x, y, z);
    group.add(mesh);
  });
  scene.add(group);

  // Live match beacon
  const beaconGeo = new THREE.SphereGeometry(0.075, 16, 16);
  const beaconMat = new THREE.MeshBasicMaterial({ color: 0xf59e0b });
  const beacon = new THREE.Mesh(beaconGeo, beaconMat);
  scene.add(beacon);

  function updateBeacon(over, wicketsLost, predictedScore) {
    const clampedOver = Math.max(5, Math.min(19, over));
    const clampedW = Math.max(0, Math.min(8, wicketsLost));
    const normScore = Math.max(0.08, Math.min(1.15, (predictedScore - 110) / 110));
    beacon.position.set(
      ((clampedOver - 5) / 14 - 0.5) * 1.8,
      -0.6 + normScore * 1.15,
      (clampedW / 8 - 0.5) * 1.6
    );
  }

  window.addEventListener('resize', () => {
    if (!wrap.clientWidth || !wrap.clientHeight) return;
    camera.aspect = wrap.clientWidth / wrap.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(wrap.clientWidth, wrap.clientHeight);
  });

  function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return { updateBeacon };
}
