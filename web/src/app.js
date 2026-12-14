// 夜雨寄北 · 交互探索
// 数据由 src/export_web.py 导出（window.YYD），和影片用同一份场景、同一条时间轴。
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

const $ = (s) => document.querySelector(s);
const FPS = 24, N = 1440, DUR = 60;
const qs = new URLSearchParams(location.search);

// ------------------------------------------------------------ 档位
function hasWebGL() { try { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')); } catch (e) { return false; } }
function autoTier() {
  if (qs.get('tier')) return qs.get('tier');
  if (!hasWebGL()) return 'compat';
  const mobile = /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent) || Math.min(screen.width, screen.height) < 700;
  const mem = navigator.deviceMemory || 4;
  return (mobile || mem < 4) ? 'lite' : 'std';
}
const TIER = autoTier();

function loadScript(src) { return new Promise((ok, no) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => no(new Error(src)); document.head.appendChild(s); }); }
function decode(key) {
  const d = window.YYD[key]; const bin = atob(d.b); const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const T = { '<f4': Float32Array, '|i1': Int8Array, '|u1': Uint8Array, '<u4': Uint32Array, '<i2': Int16Array };
  return { h: d.h, get(n) { const it = d.h.items[n]; if (!it) return null; const C = T[it.t]; return new C(u8.buffer, it.o, it.n); }, has(n) { return !!d.h.items[n]; } };
}

// ------------------------------------------------------------ 材质
const MAT = {
  earth: [.92, 0], stone: [.6, 0], wood: [.5, 0], plaster: [.9, 0], tile: [.55, 0], window: [.9, 0], skin: [.55, 0], cloth: [.85, 0], silk: [.4, 0], gauze: [.5, 0],
  leaf: [.45, 0], water: [.05, 0], glaze: [.12, 0], iron: [.4, .9], bronze: [.35, .9], wax: [.4, 0], eye: [.1, 0], letter: [.8, 0], ink: [.2, 0], lacquer: [.18, 0],
  mat: [.85, 0], bamboo: [.4, 0], wick: [.9, 0], bark: [.9, 0], moss: [.95, 0], glow: [.5, 0], hair: [.45, 0], lotus: [.6, 0], cornea: [.05, 0] };
const glows = [];   // 发光窗纸、远灯，逐帧调亮度
function material(kind, tex, skinned) {
  const [r, m] = MAT[kind] || [.6, 0];
  const mat = new THREE.MeshStandardMaterial({ name: kind, vertexColors: true, roughness: r, metalness: m, side: (kind === 'leaf' || kind === 'lotus' || kind === 'window' || kind === 'letter') ? THREE.DoubleSide : THREE.FrontSide });
  if (tex) mat.map = tex;
  if (kind === 'window' || kind === 'glow') { mat.emissive = new THREE.Color(kind === 'glow' ? 0xffa050 : 0xffb070); mat.emissiveIntensity = kind === 'glow' ? 2 : 0; glows.push([mat, kind]); }
  if (kind === 'water') { mat.color = new THREE.Color(0x0a1210); mat.vertexColors = false; mat.roughness = .08; mat.metalness = .6; }
  return mat;
}

function geometry(D, nm, extra) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(D.get(nm + '.p'), 3));
  g.setAttribute('normal', new THREE.BufferAttribute(D.get(nm + '.n'), 3, true));
  const c = D.get(nm + '.c'); const cs = c.length / (D.get(nm + '.p').length / 3);
  // 顶点色是 sRGB 字节，three 要线性：在 GPU 里由 colorSpace 处理不了顶点色，这里预先换算
  const lin = new Float32Array((c.length / cs) * 3); for (let i = 0, j = 0; i < c.length; i += cs, j += 3) { lin[j] = Math.pow(c[i] / 255, 2.2); lin[j + 1] = Math.pow(c[i + 1] / 255, 2.2); lin[j + 2] = Math.pow(c[i + 2] / 255, 2.2); }
  g.setAttribute('color', new THREE.BufferAttribute(lin, 3));
  if (D.has(nm + '.u')) g.setAttribute('uv', new THREE.BufferAttribute(D.get(nm + '.u'), 2));
  if (extra) { g.setAttribute('skinIndex', new THREE.BufferAttribute(D.get(nm + '.bi'), 4)); g.setAttribute('skinWeight', new THREE.BufferAttribute(D.get(nm + '.bw'), 4, true)); }
  g.setIndex(new THREE.BufferAttribute(D.get(nm + '.i'), 1));
  g.computeBoundingSphere(); return g;
}

// ------------------------------------------------------------ 主体
const app = { t: 0, playing: false, speed: 1, mode: 'film', follow: true };
let renderer, scene, cam, cam2, controls, P, people = [], rigids = [], lights = [], flames = [], rain, stars, water, B, X;

async function start() {
  if (TIER === 'compat') { compat(); return; }
  const bar = $('#loadbar'), msg = $('#loadmsg');
  const files = [`data/${TIER}_people.js`, `data/${TIER}_b.js`, `data/${TIER}_x.js`];
  for (let i = 0; i < files.length; i++) { msg.textContent = `载入 ${i + 1}/${files.length} …`; await loadScript(files[i]); bar.style.width = `${(i + 1) / files.length * 100}%`; }
  P = decode(`${TIER}_people`); B = decode(`${TIER}_b`); X = decode(`${TIER}_x`);
  renderer = new THREE.WebGLRenderer({ canvas: $('#gl'), antialias: TIER === 'std' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, TIER === 'std' ? 1.75 : 1));
  renderer.outputColorSpace = THREE.SRGBColorSpace; renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = TIER === 'std'; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  scene = new THREE.Scene(); scene.fog = new THREE.FogExp2(0x1a2230, .0025);
  cam = new THREE.PerspectiveCamera(40, 1, .02, 9000); cam2 = new THREE.PerspectiveCamera(40, 1, .02, 9000);
  controls = new OrbitControls(cam, renderer.domElement); controls.enableDamping = true; controls.enabled = false;
  buildSet(B, 'b'); buildSet(X, 'x'); buildPeople(); buildTracks(); buildAtmos();
  $('#loading').hidden = true; $('#ui').hidden = false;
  ui(); resize(); addEventListener('resize', resize); setTime(0); loop();
}

function buildSet(D, setn) {
  const texs = [];
  for (const k in D.h.items) if (k.startsWith('tex')) { const blob = new Blob([D.get(k)], { type: 'image/jpeg' }); const t = new THREE.TextureLoader().load(URL.createObjectURL(blob)); t.colorSpace = THREE.SRGBColorSpace; t.flipY = true; texs[+k.slice(3)] = t; }
  for (const m of D.h.meshes) {
    const g = geometry(D, m.name); const mesh = new THREE.Mesh(g, material(m.kind, m.tex >= 0 ? texs[m.tex] : null));
    mesh.receiveShadow = TIER === 'std' && setn === 'x'; mesh.castShadow = TIER === 'std' && setn === 'x' && m.kind !== 'moss';
    if (m.sway) mesh.userData.sway = true;
    scene.add(mesh);
  }
}

function buildPeople() {
  for (const pp of P.h.people) {
    const head = P.get(pp.key + '.head'), par = P.get(pp.key + '.par'); const nb = pp.bones.length; const bones = [];
    for (let i = 0; i < nb; i++) { const b = new THREE.Bone(); b.name = pp.bones[i]; bones.push(b); }
    for (let i = 0; i < nb; i++) {
      const h = [head[3 * i], head[3 * i + 1], head[3 * i + 2]];
      if (par[i] >= 0) { const q = par[i]; bones[q].add(bones[i]); bones[i].position.set(h[0] - head[3 * q], h[1] - head[3 * q + 1], h[2] - head[3 * q + 2]); }
      else bones[i].position.set(h[0], h[1], h[2]);
    }
    const root = new THREE.Group(); const M = new THREE.Matrix4(); M.set(...pp.place.flat()); root.applyMatrix4(M); scene.add(root);
    bones.forEach((b) => { if (b.parent === null || !(b.parent instanceof THREE.Bone)) root.add(b); });
    root.updateMatrixWorld(true);
    const skel = new THREE.Skeleton(bones);
    for (const part of pp.parts) {
      const g = geometry(P, part.name, true); const m = new THREE.SkinnedMesh(g, material(part.kind));
      m.castShadow = TIER === 'std'; root.add(m); m.bind(skel, root.matrixWorld.clone()); m.frustumCulled = false;
    }
    people.push({ q: Float32Array.from(P.get(pp.key + '.q'), v => v / 32767), bones, nb });
  }
}

function buildTracks() {
  P.h.rigid.forEach((kind, k) => {
    const nm = `rigid${k}`; const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(P.get(nm + '.p'), 3)); g.setAttribute('normal', new THREE.BufferAttribute(P.get(nm + '.n'), 3, true));
    const c = P.get(nm + '.c'); const lin = new Float32Array(c.length / 4 * 3); for (let i = 0, j = 0; i < c.length; i += 4, j += 3) { lin[j] = Math.pow(c[i] / 255, 2.2); lin[j + 1] = Math.pow(c[i + 1] / 255, 2.2); lin[j + 2] = Math.pow(c[i + 2] / 255, 2.2); }
    g.setAttribute('color', new THREE.BufferAttribute(lin, 3)); g.setIndex(new THREE.BufferAttribute(P.get(nm + '.i'), 1));
    const mesh = new THREE.Mesh(g, material(kind)); mesh.matrixAutoUpdate = false; scene.add(mesh);
    if (kind === 'water') water = mesh;
    rigids.push({ mesh, M: P.get(nm + '.M') });
  });
  P.h.lights.forEach((typ, k) => {
    const tr = P.get(`light${k}`); let L;
    if (typ === 2) { L = new THREE.DirectionalLight(0x9db4ff, 0); L.castShadow = TIER === 'std'; L.shadow.mapSize.set(2048, 2048); const c = L.shadow.camera; c.left = c.bottom = -4; c.right = c.top = 4; c.far = 60; scene.add(L.target); }
    else if (typ === 0) { L = new THREE.PointLight(0xffa860, 0, 0, 2); }
    else { L = new THREE.PointLight(0xffb070, 0, 0, 2); }
    L.userData = { typ, tr }; scene.add(L); lights.push(L);
  });
  const cv = document.createElement('canvas'); cv.width = cv.height = 64; const g = cv.getContext('2d'); const rg = g.createRadialGradient(32, 40, 2, 32, 34, 30);
  rg.addColorStop(0, 'rgba(255,246,220,1)'); rg.addColorStop(.35, 'rgba(255,190,90,.9)'); rg.addColorStop(1, 'rgba(255,120,30,0)'); g.fillStyle = rg; g.fillRect(0, 0, 64, 64);
  const ft = new THREE.CanvasTexture(cv);
  for (let k = 0; k < P.h.nflame; k++) { const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: ft, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true })); s.userData.tr = P.get(`flame${k}`); scene.add(s); flames.push(s); }
}

function buildAtmos() {
  // 雨：随相机的一团线段，着色器里按时间下落
  const n = TIER === 'std' ? 16000 : 5000; const pos = new Float32Array(n * 6); const seed = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { const x = Math.random() * 24 - 12, y = Math.random() * 24 - 12, z = Math.random() * 12; pos.set([x, y, z, x, y, z], i * 6); seed[2 * i] = 0; seed[2 * i + 1] = 1; }
  const top = new Float32Array(n * 2); for (let i = 0; i < n; i++) { top[2 * i] = 0; top[2 * i + 1] = 1; }
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('tail', new THREE.BufferAttribute(top, 1));
  const m = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, uniforms: { t: { value: 0 }, c: { value: new THREE.Vector3() }, a: { value: 1 } },
    vertexShader: `attribute float tail; uniform float t; uniform vec3 c; varying float v;
      void main(){ vec3 p=position; p.z=mod(p.z-t*7.0,12.0); p.xy=c.xy+mod(p.xy-c.xy+12.0,24.0)-12.0+vec2(0.4,0.15)*p.z*0.03; p.z+=c.z-5.0; p.z+=tail*0.16; p.x-=tail*0.01;
      v=tail; gl_Position=projectionMatrix*viewMatrix*vec4(p,1.0); }`,
    fragmentShader: `uniform float a; varying float v; void main(){ gl_FragColor=vec4(0.75,0.8,0.88,0.22*a*(0.4+0.6*v)); }` });
  rain = new THREE.LineSegments(g, m); rain.frustumCulled = false; scene.add(rain);
  const sp = new Float32Array(3000 * 3); for (let i = 0; i < 3000; i++) { const u = Math.random() * 2 - 1, a = Math.random() * 6.283, z = Math.abs(u); sp.set([400 + Math.sqrt(1 - z * z) * Math.cos(a) * 3000, Math.sqrt(1 - z * z) * Math.sin(a) * 3000, z * 3000], i * 3); }
  const sg = new THREE.BufferGeometry(); sg.setAttribute('position', new THREE.BufferAttribute(sp, 3));
  stars = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xffffff, size: 2.2, sizeAttenuation: false, transparent: true, opacity: .8, fog: false })); scene.add(stars);
  hemi = new THREE.HemisphereLight(0x5a6a8a, 0x1a140e, .35); scene.add(hemi);
}

// ------------------------------------------------------------ 时间
const qtmp = new THREE.Quaternion(), mtmp = new THREE.Matrix4();
function inBashan(f) { const sh = shotOf(f); return P.h.shots[sh][3] === 'b'; }
function shotOf(f) { const S = P.h.shots; for (let i = 0; i < S.length; i++) if (f >= S[i][1] && f < S[i][2]) return i; return S.length - 1; }
let waterOverride = null;
function setTime(t) {
  app.t = Math.max(0, Math.min(DUR - 1e-3, t)); const f = Math.min(N - 1, Math.floor(app.t * FPS)); const f2 = Math.min(N / 2 - 1, Math.floor(f / 2));
  for (const p of people) for (let i = 0; i < p.nb; i++) { const o = (f2 * p.nb + i) * 4; p.bones[i].quaternion.set(p.q[o], p.q[o + 1], p.q[o + 2], p.q[o + 3]); }
  for (const r of rigids) { const o = f2 * 12, M = r.M; mtmp.set(M[o], M[o + 1], M[o + 2], M[o + 3], M[o + 4], M[o + 5], M[o + 6], M[o + 7], M[o + 8], M[o + 9], M[o + 10], M[o + 11], 0, 0, 0, 1); r.mesh.matrix.copy(mtmp); }
  if (water && waterOverride !== null) { water.matrix.elements[14] = waterOverride; }
  for (const L of lights) {
    const T = L.userData.tr, o = f2 * 16;
    if (L.userData.typ === 0) { L.position.set(T[o], T[o + 1], T[o + 2]); L.intensity = (T[o + 4] + T[o + 5] + T[o + 6]) * (T[o + 3] > .1 ? 3 : 2.6); L.castShadow = false; }
    else if (L.userData.typ === 1) { L.position.set(T[o], T[o + 1] - .8, T[o + 2]); L.intensity = 0; }
    else { L.position.set(400 + T[o] * 30, T[o + 1] * 30, T[o + 2] * 30); L.target.position.set(T[o + 9], T[o + 10], T[o + 11] + 1); L.intensity = (T[o + 4] + T[o + 5] + T[o + 6]) * 4.5; }
  }
  const ib = inBashan(f);
  { const E = P.get('env'); renderer.toneMappingExposure = Math.pow(2, E[f2 * 32 + 19] - 2.5) * (ib ? 1.6 : 1.3); }   // 与影片同一曝光，按镜头变
  for (const s of flames) { const T = s.userData.tr, o = f2 * 16; s.position.set(T[o], T[o + 1], T[o + 2] + T[o + 3] * .5); const b = T[o + 5]; s.scale.set(T[o + 4] * 3.2 * (b > 0 ? 1 : 0), T[o + 3] * 1.7 * (b > 0 ? 1 : 0), 1); }
  for (const [m, k] of glows) if (k === 'window') m.emissiveIntensity = ib ? .9 : 0;
  scene.background = new THREE.Color(ib ? 0x1c2433 : 0x0c1424); scene.fog.color.set(ib ? 0x2a3447 : 0x0c1424); scene.fog.density = ib ? .0022 : .0008;
  if (hemi) hemi.intensity = ib ? 1.1 : .35;
  rain.visible = ib; stars.visible = !ib;
  if (app.follow) applyFilmCamera(cam, f);
  $('#time').value = app.t; $('#tc').textContent = `${app.t.toFixed(2)} 秒 · 第 ${f + 1} 帧 · ${P.h.shots[shotOf(f)][0]}`;
  subtitle(app.t);
}
function applyFilmCamera(c, f) {
  const C = P.get('cam'), o = f * 16; c.position.set(C[o], C[o + 1], C[o + 2]); const d = new THREE.Vector3(C[o + 3], C[o + 4], C[o + 5]);
  c.up.set(0, 0, 1); c.lookAt(c.position.clone().add(d)); const hf = Math.atan(36 / 2 / C[o + 9]);   // 竖屏保持影片的水平视角，构图不被裁掉
  c.fov = 2 * Math.atan(Math.tan(hf) / Math.min(c.aspect, 16 / 9)) * 180 / Math.PI; c.updateProjectionMatrix();
  controls.target.copy(c.position.clone().add(d.normalize().multiplyScalar(Math.max(.4, C[o + 11]))));
}
function subtitle(t) { let s = ''; for (const [txt, a, b] of P.h.subs) if (t >= a && t <= b) s = txt; const el = $('#poem'); if (el.dataset.s !== s) { el.dataset.s = s; el.textContent = s; } }

// ------------------------------------------------------------ 画面
let last = performance.now(); let hemi = null;
const TEST = qs.has('test');   // 自动测试：不跑动画循环，只在调用时画一帧
function loop() {
  if (!TEST) requestAnimationFrame(loop); const now = performance.now(); const dt = Math.min(.1, (now - last) / 1000); last = now;
  if (app.playing) { setTime(app.t + dt * app.speed); if (app.t >= DUR - .01) app.playing = false, syncPlay(); }
  if (!app.follow) controls.update();
  rain.material.uniforms.t.value = app.t; rain.material.uniforms.c.value.copy(cam.position);
  const W = innerWidth, H = innerHeight;
  if (app.mode === 'dual') {
    renderer.setScissorTest(true);
    const fb = 600; applyFilmCamera(cam, app.follow ? Math.min(N - 1, Math.floor(app.t * FPS)) : 0);
    duoCams(); renderer.setViewport(0, 0, W / 2, H); renderer.setScissor(0, 0, W / 2, H); setEnv(true); renderer.render(scene, cam2a);
    renderer.setViewport(W / 2, 0, W / 2, H); renderer.setScissor(W / 2, 0, W / 2, H); setEnv(false); renderer.render(scene, cam2);
    renderer.setScissorTest(false);
  } else { renderer.setViewport(0, 0, W, H); renderer.render(scene, cam); }
}
window.YYT = { frame() { last = performance.now() - 16; loop(); }, app: () => app, get scene() { return scene; }, get cam() { return cam; }, seek: t => setTime(t), mode: m => setMode(m) };
// 同刻双窗：左今夜（巴山屋内看窗），右他日（西窗下看两人）——两个时间在同一时刻并排
const cam2a = new THREE.PerspectiveCamera(42, 1, .02, 9000);
function duoCams() {
  const t = app.t, a = .25 * Math.sin(t * .13);
  cam2a.position.set(2.75 + .15 * Math.sin(t * .2), -.55, 1.05); cam2a.up.set(0, 0, 1); cam2a.lookAt(1.7, -1.4, .85);
  const T = P.h.table; cam2.position.set(T[0] + 1.5 * Math.cos(a), T[1] - .3 + 1.5 * Math.sin(a), T[2] + .55); cam2.up.set(0, 0, 1); cam2.lookAt(T[0] - .2, T[1], T[2] + .25);
  for (const c of [cam2a, cam2]) { c.aspect = innerWidth / 2 / innerHeight; c.updateProjectionMatrix(); }
}
function setEnv(bashan) {
  scene.background = new THREE.Color(bashan ? 0x1c2433 : 0x0c1424); scene.fog.color.copy(scene.background); scene.fog.density = bashan ? .0022 : .0008;
  rain.visible = bashan; stars.visible = !bashan;
  for (const [m, k] of glows) if (k === 'window') m.emissiveIntensity = bashan ? .9 : 0;
  // 两边的烛都点着
  for (const L of lights) if (L.userData.typ === 0) L.intensity = Math.max(L.intensity, .2 * (L.userData.tr[3] > .1 ? 3 : 2.6));
}
function resize() { const W = innerWidth, H = innerHeight; renderer.setSize(W, H, false); cam.aspect = W / H; cam.updateProjectionMatrix(); }

// ------------------------------------------------------------ 界面
function syncPlay() { $('#play').textContent = app.playing ? '暂停' : '播放'; }
function setMode(m) {
  app.mode = m; document.body.dataset.mode = m;
  for (const b of document.querySelectorAll('[data-m]')) b.classList.toggle('on', b.dataset.m === m);
  const v = $('#film'); if (m === 'film') { v.hidden = false; v.currentTime = app.t; } else { v.pause(); v.hidden = true; }
  $('#pondpanel').hidden = m !== 'pond'; $('#returnpanel').hidden = m !== 'return';
  if (m === 'pond') { app.follow = false; controls.enabled = true; cam.position.set(1.2, -10.5, 2.2); controls.target.set(-1.1, -6.4, -.2); cam.up.set(0, 0, 1); setTime(18); app.playing = false; syncPlay(); pond(); }
  if (m === 'roam' || m === 'dual') { if (m === 'roam') { app.follow = $('#follow').checked; controls.enabled = !app.follow; } }
  if (m === 'return') drawReturn();
  resize();
}
function ui() {
  for (const b of document.querySelectorAll('[data-m]')) b.onclick = () => setMode(b.dataset.m);
  $('#play').onclick = () => { app.playing = !app.playing; syncPlay(); const v = $('#film'); if (app.mode === 'film') { app.playing ? v.play() : v.pause(); } };
  $('#time').oninput = (e) => { setTime(+e.target.value); const v = $('#film'); if (app.mode === 'film') v.currentTime = app.t; };
  $('#prev').onclick = () => { app.playing = false; syncPlay(); setTime(app.t - 1 / FPS); };
  $('#next').onclick = () => { app.playing = false; syncPlay(); setTime(app.t + 1 / FPS); };
  $('#speed').onchange = (e) => { app.speed = +e.target.value; $('#film').playbackRate = app.speed; };
  $('#follow').onchange = (e) => { app.follow = e.target.checked; controls.enabled = !app.follow; if (app.follow) setTime(app.t); };
  $('#enter').onclick = () => { const v = $('#film'); app.t = v.currentTime; v.pause(); app.playing = false; syncPlay(); app.follow = false; $('#follow').checked = false; setMode('roam'); setTime(app.t); applyFilmCamera(cam, Math.floor(app.t * FPS)); controls.enabled = true; };
  const sh = $('#shots'); P.h.shots.forEach((s, i) => { const b = document.createElement('button'); b.textContent = s[0].split(' ')[0]; b.title = s[0]; b.onclick = () => { app.follow = true; $('#follow').checked = true; controls.enabled = false; setTime(s[1] / FPS + .5); if (app.mode === 'film') $('#film').currentTime = app.t; }; sh.appendChild(b); });
  const v = $('#film'); v.ontimeupdate = () => { if (app.mode === 'film' && !v.paused) { app.t = v.currentTime; $('#time').value = app.t; subtitle(app.t); } };
  for (const id of ['rainI', 'hours', 'roof']) $('#' + id).oninput = pond;
  for (const id of ['li', 'speedL']) $('#' + id).oninput = drawReturn;
  setMode('film');
}

// ------------------------------------------------------------ 尺度实验：涨秋池
function pond() {
  const R = +$('#rainI').value, h = +$('#hours').value, roof = $('#roof').checked;
  const ax = P.h.pond.ax, A = Math.PI * ax[0] * ax[1] * 1.0;           // 池面约 15.5 平方米
  const Aroof = 6.0 * 2.2 + 2.2 * 2.2, Ayard = 40, kRoof = .9, kYard = .25;  // 前坡半边屋面与院地的汇水（推演）
  const inflow = R / 1000 * h * (A + (roof ? kRoof * Aroof : 0) + kYard * Ayard);
  const rise = inflow / A; const level = P.h.water[0] + rise;
  waterOverride = level; setTime(app.t);
  const steps = Math.max(0, Math.floor((rise + .02) / .14));
  $('#pondout').innerHTML = `雨强 <b>${R}</b> 毫米/时，下 <b>${h}</b> 小时：<br>池面约 ${A.toFixed(1)} 平方米${roof ? '，前坡屋面的雨水也流进池里' : ''}，<br>水位上涨 <b>${(rise * 100).toFixed(1)} 厘米</b>，没过 <b>${steps}</b> 级石阶（每级 14 厘米）。`;
}

// ------------------------------------------------------------ 尺度实验：归期
function drawReturn() {
  const c = $('#retcv'), g = c.getContext('2d'); const W = c.width = c.clientWidth * devicePixelRatio, H = c.height = c.clientHeight * devicePixelRatio; g.clearRect(0, 0, W, H);
  const li = +$('#li').value, sp = +$('#speedL').value; const km = 2900 * li / 1000; const days = 2900 / sp;
  $('#retout').innerHTML = `梓州到长安按《旧唐书·地理志》二千九百里，一里取 <b>${li}</b> 米，单程约 <b>${km.toFixed(0)}</b> 公里；<br>每日行 <b>${sp}</b> 里，单程 <b>${days.toFixed(0)}</b> 天，一问一答 <b>${(2 * days).toFixed(0)}</b> 天。<br>你在长安问「归期」时，那是 ${days.toFixed(0)} 天以前；这封回信到你手里，又要 ${days.toFixed(0)} 天。`;
  // 时间线：问 → 到 → 今夜 → 回信到
  const k = W / (2 * days + 20), y = H * .55, x0 = W * .05;
  g.strokeStyle = '#c9b48a'; g.lineWidth = 2 * devicePixelRatio; g.beginPath(); g.moveTo(x0, y); g.lineTo(x0 + (2 * days + 10) * k, y); g.stroke();
  g.font = `${14 * devicePixelRatio}px serif`; g.fillStyle = '#e8dcc0';
  const pts = [[0, '长安：君问归期'], [days, '梓州：信到'], [days + 3, '今夜：巴山夜雨，作答'], [2 * days + 3, '长安：读到这首诗']];
  pts.forEach(([d, s], i) => { const x = x0 + d * k; g.beginPath(); g.arc(x, y, 5 * devicePixelRatio, 0, 7); g.fill(); g.save(); g.translate(x, y - (i % 2 ? -26 : 16) * devicePixelRatio); g.fillText(s, -20 * devicePixelRatio, 0); g.restore(); });
  g.fillStyle = '#8fa3c4'; g.fillText(`第 ${days.toFixed(0)} 天`, x0 + days * k - 20, y + 48 * devicePixelRatio);
}

// ------------------------------------------------------------ 兼容模式（无 WebGL）
function compat() {
  $('#loading').hidden = true; $('#ui').hidden = false; document.body.dataset.compat = '1';
  $('#gl').hidden = true; for (const b of document.querySelectorAll('[data-m="roam"],[data-m="dual"],[data-m="pond"]')) b.hidden = true;
  $('#compatnote').hidden = false;
  P = { h: { shots: [], subs: [] } };
  for (const b of document.querySelectorAll('[data-m]')) b.onclick = () => { $('#returnpanel').hidden = b.dataset.m !== 'return'; if (b.dataset.m === 'return') drawReturn(); };
  for (const id of ['li', 'speedL']) $('#' + id).oninput = drawReturn;
}

start().catch((e) => { $('#loadmsg').textContent = '载入失败：' + e.message + '。可以加 ?tier=lite 或 ?tier=compat 再试。'; console.error(e); });
