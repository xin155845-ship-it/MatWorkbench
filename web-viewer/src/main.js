import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

const viewport = document.querySelector('#viewport');
const status = document.querySelector('#status');
const report = document.querySelector('#report');

try {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  viewport.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0, 0.4, 6);
  camera.lookAt(0, 0, 0);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x69768b, 2.2));
  const light = new THREE.DirectionalLight(0xffffff, 3);
  light.position.set(3, 4, 5);
  scene.add(light);
  const geometry = new THREE.SphereGeometry(0.72, 48, 32);
  const material = new THREE.MeshStandardMaterial({ color: 0x788aa4, roughness: 0.25, metalness: 0.25 });
  const sphere = new THREE.Mesh(geometry, material);
  sphere.position.x = -0.85;
  scene.add(sphere);
  const brightMaterial = new THREE.MeshStandardMaterial({ color: 0x444444, emissive: 0x5380ac, emissiveIntensity: 4 });
  const brightSphere = new THREE.Mesh(geometry, brightMaterial);
  brightSphere.position.set(0.85, 0.1, 0);
  scene.add(brightSphere);

  const composer = new EffectComposer(renderer);
  const renderPass = new RenderPass(scene, camera);
  const bloomPass = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.45, 0.35, 1.0);
  const outputPass = new OutputPass();
  composer.addPass(renderPass);
  composer.addPass(bloomPass);
  composer.addPass(outputPass);
  const verification = {
    threeRevision: THREE.REVISION,
    webgl2: renderer.getContext() instanceof WebGL2RenderingContext,
    passes: ['RenderPass', 'UnrealBloomPass', 'OutputPass'],
    frames: 0,
    bloomEnabled: true,
    errors: [],
  };
  window.__MATWORK_RENDER_CHECK__ = verification;
  function draw() {
    composer.render();
    verification.frames += 1;
    verification.width = renderer.domElement.width;
    verification.height = renderer.domElement.height;
    verification.bloomEnabled = bloomPass.enabled;
    verification.canvasReady = renderer.domElement.width > 0 && renderer.domElement.height > 0;
    report.textContent = JSON.stringify(verification, null, 2);
    status.textContent = '渲染完成';
  }
  function resize() {
    const { width, height } = viewport.getBoundingClientRect();
    camera.aspect = width / Math.max(1, height);
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
    composer.setPixelRatio(renderer.getPixelRatio());
    composer.setSize(width, height);
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(viewport);
  document.querySelector('#bloom').addEventListener('click', (event) => {
    bloomPass.enabled = !bloomPass.enabled;
    event.currentTarget.setAttribute('aria-pressed', String(bloomPass.enabled));
    event.currentTarget.textContent = bloomPass.enabled ? '关闭辉光' : '开启辉光';
    draw();
  });
  window.addEventListener('pagehide', () => {
    observer.disconnect();
    geometry.dispose();
    material.dispose();
    brightMaterial.dispose();
    renderPass.dispose();
    bloomPass.dispose();
    outputPass.dispose();
    composer.dispose();
    renderer.dispose();
  }, { once: true });
  resize();
} catch (error) {
  status.textContent = '渲染失败';
  report.textContent = error.stack || String(error);
  window.__MATWORK_RENDER_CHECK__ = { errors: [String(error)], canvasReady: false };
  console.error(error);
}
