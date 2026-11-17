// 3D view of the lens designer: revolved lens cutaway, traced electron paths and a
// detector plane that can be dragged along the optical axis.
// Scene units: mm.  Lab (x, y, z) with z = beam direction  ->  three (x, -z, y), so the
// beam goes down the screen like in the 2D section.  Uses globals of index.html
// (P, RES, ironPoly, coilRect, colorFor, setDetector, $).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const host = document.getElementById("v3c");
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 20000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x404858, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(300, 250, 400);
scene.add(sun);

const lensG = new THREE.Group(), beamG = new THREE.Group(), detG = new THREE.Group(), axisG = new THREE.Group();
const secG = new THREE.Group();
scene.add(lensG, beamG, detG, axisG, secG);
let lensKey = "", secKey = "", framed = false, det = null, dragging = false;

// angles (azimuth phi, lathe convention: (r sin phi, -z, r cos phi)) of the section planes
function cutAngles() {
  const frac = +$("cut").value;
  if (frac > 0 && frac < 1) {
    const len = 2 * Math.PI * frac, start = Math.PI / 4 + (2 * Math.PI - len) / 2;
    return [start, start + len];
  }
  return [Math.PI / 4 + Math.PI / 2, Math.PI / 4 - Math.PI / 2];   // full plane through the axis, facing the camera
}
const dirOf = phi => new THREE.Vector3(Math.sin(phi), 0, Math.cos(phi));

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = w + "px"; renderer.domElement.style.height = h + "px";
  camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(host);

function clear(g) {
  for (const o of [...g.children]) {
    g.remove(o);
    o.traverse(c => { c.geometry?.dispose(); if (c.material) [].concat(c.material).forEach(m => { m.map?.dispose(); m.dispose(); }); });
  }
}

// ------------------------------------------------------------------ lens (solid of revolution)
function revolve(poly, color, capColor, frac) {
  const g = new THREE.Group();
  const pts = poly.map(([r, z]) => new THREE.Vector2(Math.max(r, 0), -z));
  const len = 2 * Math.PI * frac;
  const start = Math.PI / 4 + (2 * Math.PI - len) / 2;     // missing wedge faces the default camera
  const mat = new THREE.MeshStandardMaterial({ color, metalness: 0.55, roughness: 0.45, side: THREE.DoubleSide });
  g.add(new THREE.Mesh(new THREE.LatheGeometry([...pts, pts[0]], 128, start, len), mat));
  if (frac < 1) {                                         // flat caps on the two cut planes
    const shape = new THREE.Shape(pts);
    const cmat = new THREE.MeshStandardMaterial({ color: capColor, metalness: 0.2, roughness: 0.7, side: THREE.DoubleSide });
    for (const phi of [start, start + len]) {
      const m = new THREE.Mesh(new THREE.ShapeGeometry(shape), cmat);
      m.rotation.y = phi - Math.PI / 2;
      g.add(m);
    }
  }
  return g;
}

function buildLens() {
  const frac = +$("cut").value;
  const key = JSON.stringify(P) + frac;
  if (key === lensKey) return;
  lensKey = key;
  clear(lensG);
  if (frac === 0) return;
  lensG.add(revolve(ironPoly(P), 0x9aa3ad, 0xd5d9de, frac));
  const c = coilRect(P);
  lensG.add(revolve([[c[0], c[2]], [c[1], c[2]], [c[1], c[3]], [c[0], c[3]]], 0xc87533, 0xe7a86a, frac));
}

// ------------------------------------------------------------------ |B| (+ field lines) on the section planes
const imgCache = new Map();
function loadImg(src) {
  if (!imgCache.has(src)) {
    const im = new Image(); im.src = src;
    imgCache.set(src, im.decode().then(() => im));
    if (imgCache.size > 8) imgCache.delete(imgCache.keys().next().value);
  }
  return imgCache.get(src);
}
async function buildSection() {
  const fresh = RES && RES.geomKey === JSON.stringify(P);
  const on = $("sec3d").checked && fresh;
  const ax = $("bScale").value === "axis";
  const key = on ? [RES.solve_id, ax, $("secFlux").checked, $("cut").value, $("NI").value, RES.flux_lines.length, $("fluxDens").value].join("|") : "off";
  if (key === secKey) return;
  secKey = key;
  clear(secG);
  if (!on) return;
  const F = RES.field, [ra, rb, za, zb] = F.extent_mm;
  const im = await loadImg(ax ? F.png_axis : F.png);
  if (key !== secKey) return;                             // superseded while loading
  const sc = 3, cv = document.createElement("canvas");
  cv.width = im.naturalWidth * sc; cv.height = im.naturalHeight * sc;
  const g = cv.getContext("2d");
  g.imageSmoothingEnabled = true; g.drawImage(im, 0, 0, cv.width, cv.height);
  if ($("secFlux").checked) {                              // field lines (contours of r A_phi)
    for (const [col, w] of [["rgba(0,0,0,.55)", 3], ["rgba(255,255,255,.95)", 1.2]]) {   // halo, then line
      g.strokeStyle = col; g.lineWidth = w;
      for (const L of RES.flux_lines) {
        g.beginPath();
        L.forEach(([r, z], i) => { const x = (r - ra) / (rb - ra) * cv.width, y = (z - za) / (zb - za) * cv.height; i ? g.lineTo(x, y) : g.moveTo(x, y); });
        g.stroke();
      }
    }
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  for (const phi of cutAngles()) {
    const mat = new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, opacity: 0.95,
                                              polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    const m = new THREE.Mesh(new THREE.PlaneGeometry(rb - ra, zb - za), mat);
    m.position.set((ra + rb) / 2, -(za + zb) / 2, 0);      // local x = r, local y = -z
    const holder = new THREE.Group();
    holder.rotation.y = phi - Math.PI / 2;                 // same mapping as the cut caps
    holder.add(m);
    secG.add(holder);
  }
  const bmax = (ax ? F.baxis_per_At : F.bmax_per_At) * Math.abs(+$("NI").value);
  $("secScale").textContent = `|B| colour: 0 … ${ax ? "≥" : ""}${bmax.toFixed(3)} T (${ax ? "axis peak" : "whole box"}, inferno)`;
}

// ------------------------------------------------------------------ electron paths
function buildBeam(E, k) {
  clear(beamG);
  const Pth = E.paths;
  if (!Pth || !Pth.z_mm) return;
  const pointSrc = E.stats_in.r_rms_um < 1e-9;
  const key = E.p_in.map(p => pointSrc ? Math.hypot(p[2], p[3]) : Math.hypot(p[0], p[1]));
  const kmax = Math.max(1e-12, ...key);
  const pos = [], col = [];
  Pth.x_mm.forEach((X, j) => {
    const Y = Pth.y_mm[j], c = new THREE.Color(colorFor(key[j] / kmax));
    for (let i = 1; i < X.length; i++) {
      if (X[i - 1] == null || X[i] == null) continue;
      pos.push(X[i - 1] * k, -Pth.z_mm[i - 1], Y[i - 1] * k, X[i] * k, -Pth.z_mm[i], Y[i] * k);
      col.push(c.r, c.g, c.b, c.r, c.g, c.b);
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  beamG.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.75 })));
}

// ------------------------------------------------------------------ detector
function inferno(t) {
  const C = [[0, 0, 4], [66, 10, 104], [147, 38, 103], [221, 81, 58], [252, 165, 10], [252, 255, 164]];
  t = Math.min(0.9999, Math.max(0, t)) * (C.length - 1);
  const i = Math.floor(t), f = t - i;
  return C[i].map((c, q) => Math.round(c + f * (C[i + 1][q] - c)));
}

function detectorImage(E) {
  const npx = Math.max(8, Math.min(512, +$("dPix").value || 64));
  const hits = E.p_out.filter(p => p[0] != null).map(p => [p[0] / 1e3, p[1] / 1e3]);   // mm
  let w = +$("dW").value;
  if (!(w > 0)) {                                   // auto: 2.3 x the 99th percentile of |x|,|y|
    const a = hits.map(([x, y]) => Math.max(Math.abs(x), Math.abs(y))).sort((p, q) => p - q);
    w = 2.3 * Math.max(a.length ? a[Math.floor(0.99 * (a.length - 1))] : 0, 1e-3);
  }
  const H = new Float64Array(npx * npx);
  let inside = 0;
  for (const [x, y] of hits) {
    const i = Math.floor((x / w + 0.5) * npx), j = Math.floor((0.5 - y / w) * npx);   // row 0 = +y (top)
    if (i >= 0 && i < npx && j >= 0 && j < npx) { H[j * npx + i]++; inside++; }
  }
  const hmax = Math.max(1, ...H);
  const cv = document.createElement("canvas");
  cv.width = cv.height = npx;
  const g = cv.getContext("2d"), im = g.createImageData(npx, npx);
  for (let q = 0; q < H.length; q++) {
    const [r, gg, b] = inferno(H[q] / hmax);
    im.data.set([r, gg, b, 255], 4 * q);
  }
  g.putImageData(im, 0, 0);
  // inset copy (y up, axis cross)
  const out = $("detImg"), o = out.getContext("2d");
  o.imageSmoothingEnabled = false;
  o.clearRect(0, 0, out.width, out.height);
  o.drawImage(cv, 0, 0, out.width, out.height);
  o.strokeStyle = "rgba(120,220,160,.8)"; o.lineWidth = 1;
  o.beginPath(); o.moveTo(out.width / 2, 0); o.lineTo(out.width / 2, out.height); o.moveTo(0, out.height / 2); o.lineTo(out.width, out.height / 2); o.stroke();
  const um = w * 1e3, fmt = v => v >= 1000 ? (v / 1000).toFixed(2) + " mm" : v.toFixed(1) + " µm";
  $("detTitle").textContent = `detector at z = ${E.z_out_mm.toFixed(2)} mm`;
  $("detStat").innerHTML = `width ${fmt(um)} · ${npx}×${npx} px · ${(um / npx).toFixed(2)} µm/px<br>` +
    `hits ${inside} / ${E.n} (${E.n - hits.length} lost before) · peak ${hmax} e/px<br>` +
    `rms radius ${fmt(E.stats_out.r_rms_um ?? 0)} · centroid (${(E.stats_out.cx_um ?? 0).toFixed(1)}, ${(E.stats_out.cy_um ?? 0).toFixed(1)}) µm`;
  return { cv, w };
}

function buildDetector(E, k) {
  clear(detG);
  const { cv, w } = detectorImage(E);
  const tex = new THREE.CanvasTexture(cv);
  tex.flipY = false;                                // canvas top (+y) -> three -z ... see header mapping
  tex.magFilter = THREE.NearestFilter;
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = Math.max(w * k, 0.5);                   // keep it visible next to the lens
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(s, s),
    new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true, opacity: 0.95 }));
  plane.rotation.x = -Math.PI / 2;
  const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(s, s)),
    new THREE.LineBasicMaterial({ color: 0x2ecc71 }));
  frame.rotation.x = -Math.PI / 2;
  // a larger, invisible grab ring makes the small detector easy to drag
  const grab = new THREE.Mesh(new THREE.RingGeometry(0, Math.max(s, 12), 32),
    new THREE.MeshBasicMaterial({ color: 0x2ecc71, transparent: true, opacity: 0.12, side: THREE.DoubleSide, depthWrite: false }));
  grab.rotation.x = -Math.PI / 2;
  det = new THREE.Group();
  det.add(plane, frame, grab);
  det.position.y = -E.z_out_mm;
  det.userData.grab = grab;
  detG.add(det);
}

function buildAxis(z0, z1) {
  clear(axisG);
  const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -z0, 0), new THREE.Vector3(0, -z1, 0)]);
  const l = new THREE.Line(g, new THREE.LineDashedMaterial({ color: 0x888888, dashSize: 2, gapSize: 2 }));
  l.computeLineDistances();
  axisG.add(l);
}

function frame(z0, z1) {
  const R = Math.max(P.r_out, 10), zc = (z0 + z1) / 2, span = Math.max(z1 - z0, 2 * R);
  controls.target.set(0, -zc, 0);
  const d = 2.1 * span / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / 2;
  camera.position.set(d * 0.62, -zc + d * 0.28, d * 0.62);
  controls.update();
}

// ------------------------------------------------------------------ drag the detector along the axis
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pointerRay(ev) {
  const b = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - b.left) / b.width) * 2 - 1, -((ev.clientY - b.top) / b.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
}
function axisPlaneY() {                              // vertical plane through the axis, facing the camera
  const n = new THREE.Vector3().subVectors(camera.position, controls.target).setY(0).normalize();
  const hit = new THREE.Vector3();
  return ray.ray.intersectPlane(new THREE.Plane(n, 0), hit) ? hit.y : null;
}
renderer.domElement.addEventListener("pointerdown", ev => {
  pointerRay(ev);
  if (!det) return;
  if (ray.intersectObjects(det.children, false).length) {
    dragging = true; controls.enabled = false;
    renderer.domElement.setPointerCapture(ev.pointerId);
  }
});
renderer.domElement.addEventListener("pointermove", ev => {
  pointerRay(ev);
  if (!det) return;
  if (!dragging) {
    renderer.domElement.style.cursor = ray.intersectObjects(det.children, false).length ? "ns-resize" : "";
    return;
  }
  const y = axisPlaneY();
  if (y == null) return;
  const z = Math.round(-y * 4) / 4;                  // 0.25 mm steps
  const zmin = (RES.ensemble?.z_in_mm ?? -1e9) + 0.5;
  if (z <= zmin) return;
  det.position.y = -z;
  setDetector(z, true);                              // debounced re-trace
});
renderer.domElement.addEventListener("pointerup", () => {
  dragging = false; controls.enabled = true;
});

$("resetCam").onclick = () => { framed = false; window.update3D(); };
$("cut").onchange = () => { lensKey = ""; secKey = ""; window.update3D(); };
for (const id of ["sec3d", "secFlux"]) $(id).onchange = () => { secKey = ""; window.update3D(); };
$("bScale").addEventListener("change", () => window.update3D());
for (const id of ["dW", "dPix", "xScale"]) $(id).onchange = () => window.update3D();

window.update3D = function () {
  if (!VIEW3D || !RES || !P) return;
  resize();
  buildLens();
  buildSection();
  const E = RES.ensemble;
  if (!E) return;
  const k = Math.max(1, +$("xScale").value || 1);
  buildBeam(E, k);
  if (!dragging) buildDetector(E, k); else detectorImage(E);
  $("dZ").value = E.z_out_mm.toFixed(2);
  $("dZr").min = Math.floor(E.z_in_mm + 1); $("dZr").max = Math.max(300, Math.ceil(E.z_out_mm + 50));
  $("dZr").value = E.z_out_mm;
  const z0 = Math.min(E.z_in_mm, -P.h_up - (P.margin_z ?? 15)), z1 = Math.max(E.z_out_mm, P.h_dn + (P.margin_z ?? 15));
  buildAxis(z0 - 5, z1 + 5);
  if (!framed) { frame(z0, z1); framed = true; }
  $("v3msg").innerHTML = `gap centre at z = 0 · source z = ${E.z_in_mm.toFixed(1)} mm · detector z = ${E.z_out_mm.toFixed(2)} mm<br>` +
    `${E.paths?.x_mm?.length ?? 0} of ${E.n} electron paths drawn` + (k > 1 ? ` · transverse ×${k} (beam + detector only)` : "") +
    (E.note ? `<br>${E.note}` : "");
};

window.__view3d = { camera, renderer, section: secG };   // for inspection / tests
(function loop() { controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); })();
window.update3D();
