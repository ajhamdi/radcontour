"""A self-contained HTML viewer of a result: axial, coronal and sagittal views with the masks (linked by a crosshair,
scroll to move through slices, CT window presets), the 3D surfaces, and the measurements.

The scan, the masks and the surfaces are embedded in the file (compressed), so ``viewer.html`` opens by double click
in any recent browser and can be sent as one file. The 3D panel loads three.js from a CDN; without internet access
the slice views still work. Large scans are downsampled in-plane to keep the file small (``max_voxels``).
"""

from __future__ import annotations

import base64
import gzip
import html
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .export import build_meshes, color, labelmap, mesh_centre, write_glb
from .prompts import CT_WINDOWS

THREE = "https://cdn.jsdelivr.net/npm/three@0.170.0"


def _b64gz(arr: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(np.ascontiguousarray(arr).tobytes(), 6)).decode()


def _encode_volume(vol: np.ndarray, modality: str) -> tuple:
    """-> (uint16 array, offset, scale): value = stored * scale + offset."""
    if modality == "CT":
        return (np.clip(vol, -1024, 3071) + 1024).astype(np.uint16), -1024.0, 1.0
    lo, hi = np.percentile(vol[::2, ::2, ::2], [0.0, 99.9])
    scale = max(float(hi - lo), 1e-6) / 4095.0
    return np.clip((vol - lo) / scale, 0, 4095).astype(np.uint16), float(lo), float(scale)


def _windows(vol: np.ndarray, modality: str, first: str | None) -> list:
    if modality == "CT":
        names = [first] if first in CT_WINDOWS else []
        names += [n for n in ("soft_tissue", "lung", "bone", "liver", "brain", "mediastinum") if n not in names]
        return [{"name": n.replace("_", " "), "level": CT_WINDOWS[n][0], "width": CT_WINDOWS[n][1]} for n in names]
    s = vol[::3, ::3, ::3]
    fg = s[s > np.percentile(s, 5)]
    lo, hi = np.percentile(fg if fg.size > 100 else s, [0.5, 99.5] if modality == "MR" else [1.0, 99.8])
    if modality == "PET":
        lo = 0.0
    return [{"name": "auto", "level": float((lo + hi) / 2), "width": float(max(hi - lo, 1e-6))},
            {"name": "wide", "level": float((lo + hi) / 2), "width": float(max(hi - lo, 1e-6) * 2)}]


def build(path: Path, vol: np.ndarray, spacing: tuple, modality: str, masks: dict, *, ref=None, title: str = "",
          subtitle: str = "", measurements: list | None = None, window: str | None = None, meshes: list | None = None,
          max_voxels: int = 6_000_000) -> Path:
    """Write viewer.html. vol / masks are (z, y, x) on the LPS grid; ref is the SimpleITK image (for the surfaces);
    meshes = export.build_meshes(masks, ref) when already computed."""
    names = list(masks)
    lab = labelmap(masks) if masks else np.zeros(vol.shape, np.uint8)
    sp = np.array(spacing, float)
    Z, Y, X = vol.shape
    f_xy = max(1.0, np.sqrt(vol.size / max_voxels))
    f_z = max(1.0, vol.size / (f_xy * f_xy) / max_voxels)
    if f_xy > 1.0 or f_z > 1.0:
        zoom = (1.0 / f_z, 1.0 / f_xy, 1.0 / f_xy)
        v = ndi.zoom(vol.astype(np.float32), zoom, order=1)
        lab = ndi.zoom(lab, zoom, order=0)
        sp = sp * np.array(vol.shape) / np.array(v.shape)
    else:
        v = vol
    enc, offset, scale = _encode_volume(v, modality)
    if meshes is None:
        meshes = build_meshes(masks, ref, max_faces=60_000) if (ref is not None and masks) else []
    glb_b64, centre = "", mesh_centre(meshes)   # surfaces.glb is centred on this point (LPS mm)
    if meshes:
        with tempfile.TemporaryDirectory() as td:
            write_glb(Path(td) / "s.glb", meshes)
            glb_b64 = base64.b64encode((Path(td) / "s.glb").read_bytes()).decode()
    meta = {
        "shape": list(enc.shape), "spacing": [float(s) for s in sp], "offset": offset, "scale": scale,
        "modality": modality, "names": names, "colors": [list(color(i)) for i in range(len(names))],
        "windows": _windows(vol, modality, window), "origin": list(ref.GetOrigin()) if ref is not None else [0, 0, 0],
        "fullSpacing": [float(s) for s in spacing], "fullShape": [Z, Y, X], "centre": centre,
        "measurements": measurements or [], "title": title, "subtitle": subtitle, "downsampled": bool(f_xy > 1 or f_z > 1),
    }
    page = (TEMPLATE.replace("__TITLE__", html.escape(title or "RadContour result"))
            .replace("__THREE__", THREE)
            .replace("__META__", json.dumps(meta))
            .replace("__VOL__", _b64gz(enc)).replace("__LAB__", _b64gz(lab.astype(np.uint8)))
            .replace("__GLB__", glb_b64))
    Path(path).write_text(page, encoding="utf-8")
    return Path(path)


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#0f1115;--panel:#181b22;--line:#2a2f3a;--text:#e8eaf0;--muted:#9aa3b2;--accent:#4f8cff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:14px 18px;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:8px 24px;align-items:baseline}
header h1{font-size:18px;margin:0}header .sub{color:var(--muted)}
.warn{margin-left:auto;color:#ffb347;font-size:12px}
.bar{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;padding:10px 18px;border-bottom:1px solid var(--line)}
.bar label{color:var(--muted);font-size:13px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border:1px solid var(--line);border-radius:14px;cursor:pointer;user-select:none}
.chip i{width:11px;height:11px;border-radius:3px;display:inline-block}.chip.off{opacity:.35}
select,input[type=range]{accent-color:var(--accent)}select{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:3px 6px}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;padding:10px 18px}
.pane{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px;display:flex;flex-direction:column;min-width:0}
.pane h2{font-size:13px;margin:0 0 6px;color:var(--muted);font-weight:600;display:flex;justify-content:space-between}
.view{position:relative;flex:1;min-height:300px;display:flex;align-items:center;justify-content:center;background:#000;border-radius:6px;overflow:hidden}
.view canvas{max-width:100%;max-height:100%;image-rendering:auto;cursor:crosshair}
.ori{position:absolute;color:#ffd400;font:600 12px system-ui;pointer-events:none}
.view input[type=range]{position:absolute;bottom:6px;left:10%;width:80%}
#three{width:100%;height:100%;min-height:300px}#three canvas{cursor:grab}
.note{color:var(--muted);font-size:12px;padding:10px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:600}
.tablewrap{overflow-x:auto;padding:0 18px 10px}footer{color:var(--muted);font-size:12px;padding:6px 18px 18px}
@media (max-width:820px){main{grid-template-columns:1fr}.warn{margin-left:0}}
</style>
<script type="importmap">{"imports":{"three":"__THREE__/build/three.module.js","three/addons/":"__THREE__/examples/jsm/"}}</script>
</head><body>
<header><h1 id="title"></h1><span class="sub" id="subtitle"></span><span class="warn">Research use only. Not for diagnosis or treatment decisions.</span></header>
<div class="bar"><span id="chips"></span>
<label>Window <select id="win"></select></label>
<label>Mask opacity <input id="alpha" type="range" min="0" max="100" value="45"></label>
<label><input id="outline" type="checkbox"> outlines only</label>
<label>3D opacity <input id="alpha3d" type="range" min="10" max="100" value="100"></label></div>
<main>
<div class="pane"><h2><span>Axial</span><span id="axial-pos"></span></h2><div class="view" id="axial"></div></div>
<div class="pane"><h2><span>Coronal</span><span id="coronal-pos"></span></h2><div class="view" id="coronal"></div></div>
<div class="pane"><h2><span>Sagittal</span><span id="sagittal-pos"></span></h2><div class="view" id="sagittal"></div></div>
<div class="pane"><h2><span>3D surfaces</span><span>drag to rotate, scroll to zoom</span></h2><div class="view" id="threewrap"><div id="three"></div></div></div>
</main>
<div class="tablewrap"><table id="meas"></table></div>
<footer>Click a view to move the crosshair; scroll over it (or use the slider) to change the slice. Axial views are in radiological convention (patient right on the image left). <span id="ds"></span> Made with RadContour.</footer>
<script id="meta" type="application/json">__META__</script>
<script id="vol" type="text/plain">__VOL__</script>
<script id="lab" type="text/plain">__LAB__</script>
<script id="glb" type="text/plain">__GLB__</script>
<script>
const M = JSON.parse(document.getElementById('meta').textContent);
const [Z, Y, X] = M.shape, [sz, sy, sx] = M.spacing;
document.getElementById('title').textContent = M.title || 'RadContour result';
document.getElementById('subtitle').textContent = M.subtitle || '';
if (M.downsampled) document.getElementById('ds').textContent = 'The scan is shown downsampled to keep this file small; the saved masks are full resolution.';
async function unpack(id, Type) {
  const b64 = document.getElementById(id).textContent.trim();
  const blob = await (await fetch('data:application/octet-stream;base64,' + b64)).blob();
  const buf = await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return new Type(buf);
}
const st = {k: {axial: Math.floor(Z/2), coronal: Math.floor(Y/2), sagittal: Math.floor(X/2)}, on: M.names.map(() => true),
            alpha: .45, outline: false, win: M.windows[0]};
let vol, lab, lut = new Uint8Array(4096);
function makeLut() {
  const lo = (st.win.level - st.win.width/2 - M.offset) / M.scale, hi = (st.win.level + st.win.width/2 - M.offset) / M.scale;
  for (let i = 0; i < 4096; i++) lut[i] = Math.max(0, Math.min(255, Math.round((i - lo) / Math.max(hi - lo, 1e-6) * 255)));
}
const planes = {
  axial:    {w: X, h: Y, pw: sx, ph: sy, n: Z, idx: (r, c, k) => (k*Y + r)*X + c, ori: ['A','P','R','L']},
  coronal:  {w: X, h: Z, pw: sx, ph: sz, n: Y, idx: (r, c, k) => ((Z-1-r)*Y + k)*X + c, ori: ['S','I','R','L']},
  sagittal: {w: Y, h: Z, pw: sy, ph: sz, n: X, idx: (r, c, k) => ((Z-1-r)*Y + c)*X + k, ori: ['S','I','A','P']},
};
const cols = M.colors;
const views = {};
for (const [name, p] of Object.entries(planes)) {
  const box = document.getElementById(name);
  const cv = document.createElement('canvas');
  const scale = 512 / Math.max(p.w * p.pw, p.h * p.ph);
  cv.width = Math.round(p.w * p.pw * scale); cv.height = Math.round(p.h * p.ph * scale);
  box.appendChild(cv);
  for (const [i, pos] of [[0,'top:4px;left:50%'],[1,'bottom:28px;left:50%'],[2,'left:6px;top:45%'],[3,'right:6px;top:45%']]) {
    const s = document.createElement('span'); s.className = 'ori'; s.style.cssText = pos; s.textContent = p.ori[i]; box.appendChild(s);
  }
  const sl = document.createElement('input'); sl.type = 'range'; sl.min = 0; sl.max = p.n - 1; box.appendChild(sl);
  const off = document.createElement('canvas'); off.width = p.w; off.height = p.h;
  views[name] = {cv, off, sl, p};
  sl.oninput = () => { st.k[name] = +sl.value; drawAll(); };
  cv.addEventListener('wheel', e => { e.preventDefault(); st.k[name] = Math.max(0, Math.min(p.n-1, st.k[name] + Math.sign(e.deltaY))); drawAll(); }, {passive: false});
  cv.addEventListener('click', e => {
    const r = cv.getBoundingClientRect(), c = Math.floor((e.clientX - r.left) / r.width * p.w), rr = Math.floor((e.clientY - r.top) / r.height * p.h);
    if (name === 'axial') { st.k.sagittal = c; st.k.coronal = rr; }
    if (name === 'coronal') { st.k.sagittal = c; st.k.axial = Z-1-rr; }
    if (name === 'sagittal') { st.k.coronal = c; st.k.axial = Z-1-rr; }
    drawAll();
  });
}
function draw(name) {
  const {cv, off, sl, p} = views[name], k = st.k[name];
  sl.value = k;
  const ctx = off.getContext('2d'), im = ctx.createImageData(p.w, p.h), d = im.data;
  const a = st.alpha;
  for (let r = 0; r < p.h; r++) for (let c = 0; c < p.w; c++) {
    const i = p.idx(r, c, k), g = lut[vol[i]], o = (r*p.w + c) * 4;
    let R = g, G = g, B = g;
    const l = lab[i];
    if (l && st.on[l-1]) {
      let edge = true;
      if (st.outline) {
        edge = false;
        for (const [dr, dc] of [[1,0],[-1,0],[0,1],[0,-1]]) {
          const r2 = r + dr, c2 = c + dc;
          if (r2 < 0 || c2 < 0 || r2 >= p.h || c2 >= p.w || lab[p.idx(r2, c2, k)] !== l) { edge = true; break; }
        }
      }
      if (edge) { const [cr, cg, cb] = cols[l-1], aa = st.outline ? 1 : a; R = g*(1-aa) + cr*aa; G = g*(1-aa) + cg*aa; B = g*(1-aa) + cb*aa; }
    }
    d[o] = R; d[o+1] = G; d[o+2] = B; d[o+3] = 255;
  }
  ctx.putImageData(im, 0, 0);
  const c2 = cv.getContext('2d');
  c2.imageSmoothingEnabled = true; c2.drawImage(off, 0, 0, cv.width, cv.height);
  c2.strokeStyle = 'rgba(79,140,255,.55)'; c2.lineWidth = 1;
  let cx, cy;
  if (name === 'axial') { cx = st.k.sagittal; cy = st.k.coronal; }
  if (name === 'coronal') { cx = st.k.sagittal; cy = Z-1-st.k.axial; }
  if (name === 'sagittal') { cx = st.k.coronal; cy = Z-1-st.k.axial; }
  const fx = cv.width / p.w, fy = cv.height / p.h;
  c2.beginPath(); c2.moveTo((cx+.5)*fx, 0); c2.lineTo((cx+.5)*fx, cv.height); c2.moveTo(0, (cy+.5)*fy); c2.lineTo(cv.width, (cy+.5)*fy); c2.stroke();
  const mm = name === 'axial' ? k*sz : name === 'coronal' ? k*sy : k*sx;
  document.getElementById(name + '-pos').textContent = `slice ${k+1} / ${p.n} (${mm.toFixed(0)} mm)`;
}
let on3d = () => {};
function drawAll() { for (const n in views) draw(n); on3d(); }
// controls
const chips = document.getElementById('chips');
M.names.forEach((n, i) => {
  const c = document.createElement('span'); c.className = 'chip';
  c.innerHTML = `<i style="background:rgb(${cols[i].join(',')})"></i>`; c.append(n);
  c.onclick = () => { st.on[i] = !st.on[i]; c.classList.toggle('off', !st.on[i]); drawAll(); };
  chips.appendChild(c);
});
const win = document.getElementById('win');
M.windows.forEach((w, i) => { const o = document.createElement('option'); o.value = i; o.textContent = `${w.name}`; win.appendChild(o); });
win.onchange = () => { st.win = M.windows[+win.value]; makeLut(); drawAll(); };
document.getElementById('alpha').oninput = e => { st.alpha = e.target.value / 100; drawAll(); };
document.getElementById('outline').onchange = e => { st.outline = e.target.checked; drawAll(); };
// measurements
const rows = M.measurements;
if (rows.length) {
  const cols_ = [['target','Target'],['volume_ml','Volume (ml)'],['parts','Parts'],['longest_axial_diameter_mm','Longest axial diam. (mm)'],
    ['extent_left_right_mm','L-R (mm)'],['extent_front_back_mm','A-P (mm)'],['extent_head_foot_mm','S-I (mm)'],['intensity_mean','Mean intensity'],['dice','Dice vs. reference']];
  const used = cols_.filter(([k]) => rows.some(r => r[k] !== undefined));
  document.getElementById('meas').innerHTML = '<tr>' + used.map(c => `<th>${c[1]}</th>`).join('') + '</tr>' +
    rows.map(r => '<tr>' + used.map(([k]) => `<td>${r[k] === undefined ? '' : (r.found === false && k !== 'target' ? 'not found' : r[k])}</td>`).join('') + '</tr>').join('');
}
(async () => {
  vol = await unpack('vol', Uint16Array); lab = await unpack('lab', Uint8Array);
  // start at the centre of the first found target
  for (let l = 1; l <= M.names.length; l++) {
    let s = [0,0,0], n = 0;
    for (let z = 0; z < Z; z += 1) for (let y = 0; y < Y; y += 2) for (let x = 0; x < X; x += 2) if (lab[(z*Y + y)*X + x] === l) { s[0]+=z; s[1]+=y; s[2]+=x; n++; }
    if (n) { st.k.axial = Math.round(s[0]/n); st.k.coronal = Math.round(s[1]/n); st.k.sagittal = Math.round(s[2]/n); break; }
  }
  makeLut(); drawAll();
})();
</script>
<script type="module">
const M = JSON.parse(document.getElementById('meta').textContent);
const host = document.getElementById('three');
const b64 = document.getElementById('glb').textContent.trim();
if (!b64) { host.innerHTML = '<div class="note">No surface to show (no target was found).</div>'; }
else {
  try {
    const THREE = await import('three');
    const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
    const { GLTFLoader } = await import('three/addons/loaders/GLTFLoader.js');
    const W = () => host.clientWidth || 400, H = () => host.clientHeight || 300;
    const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
    renderer.setPixelRatio(window.devicePixelRatio); renderer.setSize(W(), H()); host.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.8); sun.position.set(0.3, 1, 1); scene.add(sun);
    const camera = new THREE.PerspectiveCamera(35, W()/H(), 0.001, 100);
    const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
    const bin = await (await fetch('data:model/gltf-binary;base64,' + b64)).arrayBuffer();
    const gltf = await new GLTFLoader().parseAsync(bin, '');
    scene.add(gltf.scene);
    const box = new THREE.Box3().setFromObject(gltf.scene), size = box.getSize(new THREE.Vector3()), r = Math.max(size.x, size.y, size.z);
    camera.position.set(0, r * 0.25, r * 2.6); controls.target.set(0, 0, 0); controls.update();
    // slice planes at the crosshair (only when the centre of the surfaces is known)
    const planeMat = new THREE.MeshBasicMaterial({color: 0x4f8cff, transparent: true, opacity: 0.05, side: THREE.DoubleSide, depthWrite: false});
    const edgeMat = new THREE.LineBasicMaterial({color: 0x4f8cff, transparent: true, opacity: 0.6});
    const [Zf, Yf, Xf] = M.fullShape, [fz, fy, fx] = M.fullSpacing, [Z, Y, X] = M.shape;
    const ext = [Xf*fx/1000, Zf*fz/1000, Yf*fy/1000];
    const pAx = new THREE.Mesh(new THREE.PlaneGeometry(ext[0], ext[2]), planeMat); pAx.rotation.x = -Math.PI/2;
    const pCo = new THREE.Mesh(new THREE.PlaneGeometry(ext[0], ext[1]), planeMat);
    const pSa = new THREE.Mesh(new THREE.PlaneGeometry(ext[2], ext[1]), planeMat); pSa.rotation.y = Math.PI/2;
    if (M.centre) {
      const o = M.origin, c = M.centre;                      // LPS mm; glTF: x = L, y = S, z = -P (metres, centred)
      const mid = [(o[0] + Xf*fx/2 - c[0])/1000, (o[2] + Zf*fz/2 - c[2])/1000, -(o[1] + Yf*fy/2 - c[1])/1000];
      for (const p of [pAx, pCo, pSa]) { p.add(new THREE.LineSegments(new THREE.EdgesGeometry(p.geometry), edgeMat)); p.position.set(...mid); scene.add(p); }
      const sc = [Zf/Z, Yf/Y, Xf/X];
      window.__setPlanes = k => {
        pAx.position.y = (o[2] + k.axial*sc[0]*fz - c[2]) / 1000;
        pCo.position.z = -(o[1] + k.coronal*sc[1]*fy - c[1]) / 1000;
        pSa.position.x = (o[0] + k.sagittal*sc[2]*fx - c[0]) / 1000;
      };
    }
    const byName = {}; gltf.scene.traverse(o => { if (o.isMesh) byName[o.name] = o; if (o.isMesh) { o.material.transparent = true; } });
    document.getElementById('alpha3d').oninput = e => { for (const m of Object.values(byName)) { m.material.opacity = e.target.value/100; m.material.depthWrite = e.target.value >= 100; } };
    const chips = document.querySelectorAll('.chip');
    const sync = () => { M.names.forEach((n, i) => { gltf.scene.traverse(o => { if (o.name === n) o.visible = !chips[i].classList.contains('off'); }); }); };
    chips.forEach(c => c.addEventListener('click', sync));
    window.__on3d = () => {};
    new ResizeObserver(() => { renderer.setSize(W(), H()); camera.aspect = W()/H(); camera.updateProjectionMatrix(); }).observe(host);
    (function loop() { requestAnimationFrame(loop); controls.update(); renderer.render(scene, camera); })();
  } catch (e) {
    host.innerHTML = '<div class="note">The 3D view needs internet access to load three.js (' + e + '). The slice views work offline. The surfaces are also in surfaces.glb.</div>';
  }
}
</script>
<script>
// link the crosshair to the 3D slice planes once the module above has set them up
setInterval(() => { if (window.__setPlanes && typeof st !== 'undefined') window.__setPlanes(st.k); }, 120);
</script>
</body></html>
"""
