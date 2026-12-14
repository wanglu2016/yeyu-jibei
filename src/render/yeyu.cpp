// 夜雨寄北 | CPU 光线追踪渲染器（Embree 4 + OpenMP）
// 结构沿用 wanglu2016/mizhou 的 film.cpp：静态几何建一次 BVH，动态几何（蒙皮人物、动画道具、摆动植物）每帧重建；
// 新增：烛火球光源软阴影、窗纸透光与窗光面光源、逐顶点烘焙的一次反弹、皮肤次表面近似、湿面与水面反射、
// 雨丝（下落坐标系里的三维网格）、雨点涟漪、体积烛焰、景深、泛光、时间累积。
//
// 用法：
//   yeyu scene.bin W still OUT f1 [f2 ...]  [spp]    逐帧样张，写 OUT/f????.ppm；spp 为同一帧累积次数
//   yeyu scene.bin W range LO HI                       连续帧原始 RGB24 写到标准输出（交给 ffmpeg）
// 环境变量 YY_QUALITY=0/1/2 控制烘焙采样，YY_SPP_IND 控制人物间接光采样。
#include <embree4/rtcore.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <array>
#include <string>
#include <fstream>
#include "vec.h"
using namespace std;

// ------------------------------------------------------------------ 数据
struct Tex { int w = 0, h = 0; vector<V> lin;
  V get(float u, float v) const { if (!w) return ONE; u = u - floorf(u); v = v - floorf(v); float x = u * w - .5f, y = (1 - v) * h - .5f; int i = (int)floorf(x), j = (int)floorf(y); float fx = x - i, fy = y - j;
    auto at = [&](int a, int b) { a = (a % w + w) % w; b = min(max(b, 0), h - 1); return lin[b * w + a]; };
    return mix(mix(at(i, j), at(i + 1, j), fx), mix(at(i, j + 1), at(i + 1, j + 1), fx), fy); } };
struct Mesh { int nv, nf, kind, flags, tex; vector<V> p, n; vector<array<uint8_t, 4>> c; vector<float> uv; vector<uint32_t> f; vector<array<uint8_t, 4>> bi, bw; };
struct M34 { float a[12]; V mul(V p, float w = 1) const { return {a[0] * p.x + a[1] * p.y + a[2] * p.z + a[3] * w, a[4] * p.x + a[5] * p.y + a[6] * p.z + a[7] * w, a[8] * p.x + a[9] * p.y + a[10] * p.z + a[11] * w}; } };
enum { K_EARTH, K_STONE, K_WOOD, K_PLASTER, K_TILE, K_WINDOW, K_SKIN, K_CLOTH, K_SILK, K_GAUZE, K_LEAF, K_WATER, K_GLAZE, K_IRON, K_BRONZE, K_WAX, K_EYE, K_LETTER, K_INK, K_LACQUER, K_MAT, K_BAMBOO, K_WICK, K_BARK, K_MOSS, K_GLOW, K_HAIR, K_LOTUS, K_CORNEA };
struct MatP { float rough, f0, sheen, wetable, trans; };
MatP MATS[32] = {
  {.92f, .02f, 0, 1, 0}, {.62f, .03f, 0, 1, 0}, {.5f, .035f, 0, .6f, 0}, {.9f, .02f, 0, .3f, 0}, {.55f, .035f, 0, 1, 0}, {.9f, .02f, 0, 0, .45f},
  {.52f, .022f, 0, 0, 0}, {.8f, .018f, .35f, .3f, 0}, {.35f, .04f, .7f, .2f, 0}, {.45f, .03f, .5f, 0, 0}, {.42f, .035f, 0, 1, .35f}, {.02f, .02f, 0, 0, 0},
  {.07f, .045f, 0, 0, 0}, {.38f, .55f, 0, 0, 0}, {.3f, .7f, 0, 0, 0}, {.32f, .03f, 0, 0, .3f}, {.05f, .03f, 0, 0, 0}, {.75f, .02f, 0, 0, .1f},
  {.12f, .05f, 0, 0, 0}, {.1f, .05f, 0, 0, 0}, {.85f, .02f, .2f, .2f, 0}, {.35f, .04f, 0, 1, 0}, {.9f, .02f, 0, 0, 0}, {.9f, .02f, 0, 1, 0},
  {.9f, .02f, 0, 1, 0}, {.9f, .02f, 0, 0, 0}, {.3f, .045f, .4f, 0, 0}, {.5f, .03f, 0, 1, .25f}, {.03f, .03f, 0, 0, 0}, {.5f, .03f, 0, 0, 0}, {.5f, .03f, 0, 0, 0}, {.5f, .03f, 0, 0, 0}};
constexpr int NCH = 6;
struct Geo {
  vector<V> p, n, alb; vector<uint8_t> aux; vector<float> uv; vector<uint32_t> f; vector<uint16_t> kind; vector<int16_t> tex; vector<uint8_t> dyn;
  vector<float> ao; vector<float> G[NCH]; vector<V> H[NCH];
  RTCScene scene = nullptr;
  void clear() { p.clear(); n.clear(); alb.clear(); aux.clear(); uv.clear(); f.clear(); kind.clear(); tex.clear(); }
};
struct Light { int type, ch; V pos; float rad; V col; V u, v; V L; V dir; float ang; bool window; float T; };
struct Flame { V base; float h, w, bright, sx, sy, smoky, ember; int light; };
struct Cam { V pos, d, r, u; float focal, sensor, focus, fstop, f; int shot; };

RTCDevice dev; Geo S, D; vector<Mesh> meshes; vector<Tex> texs; int F;
struct Stat { int m; M34 M; }; vector<Stat> stats;
struct Sway { int m; M34 M; float P[16]; }; vector<Sway> sways;
struct Rigid { int m; vector<M34> M; }; vector<Rigid> rigids;
struct Arm { int nb; vector<M34> M; }; vector<Arm> arms;
struct Skin { int m, a; }; vector<Skin> skins;
struct LightTrack { int type; vector<array<float, 16>> P; }; vector<LightTrack> ltracks;
vector<array<float, 16>> flameTracks[8]; int nflame = 0;
vector<array<float, 16>> camT; vector<array<float, 32>> envT;
vector<Light> lights; vector<Flame> flames; array<float, 32> env; float T; // 当前帧
Cam cam, pcam; int W, Hh; float pixA;
double t0; void logt(const char* s) { fprintf(stderr, "%-28s %8.2f s\n", s, omp_get_wtime() - t0); }
inline V srgb2lin(V c) { auto f = [](float x) { return x <= .04045f ? x / 12.92f : powf((x + .055f) / 1.055f, 2.4f); }; return {f(c.x), f(c.y), f(c.z)}; }

template <class Tt> void rd(FILE* f, Tt* p, size_t n) { if (fread(p, sizeof(Tt), n, f) != n) { fprintf(stderr, "short read\n"); exit(1); } }
template <class Tt> Tt rd1(FILE* f) { Tt v; rd(f, &v, 1); return v; }

void load(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  char mg[4]; rd(f, mg, 4); uint32_t ver = rd1<uint32_t>(f); F = rd1<uint32_t>(f); (void)ver;
  int nt = rd1<uint32_t>(f); texs.resize(nt);
  for (auto& t : texs) { t.w = rd1<uint32_t>(f); t.h = rd1<uint32_t>(f); vector<uint8_t> b(t.w * t.h * 3); rd(f, b.data(), b.size()); t.lin.resize(t.w * t.h);
    for (int i = 0; i < t.w * t.h; i++) t.lin[i] = srgb2lin(V{b[3 * i] / 255.f, b[3 * i + 1] / 255.f, b[3 * i + 2] / 255.f}); }
  int nm = rd1<uint32_t>(f); meshes.resize(nm);
  for (auto& m : meshes) {
    m.nv = rd1<uint32_t>(f); m.nf = rd1<uint32_t>(f); m.kind = rd1<uint32_t>(f); m.flags = rd1<uint32_t>(f); m.tex = rd1<int32_t>(f);
    m.p.resize(m.nv); m.n.resize(m.nv); m.c.resize(m.nv); rd(f, m.p.data(), m.nv); rd(f, m.n.data(), m.nv); rd(f, m.c.data(), m.nv);
    if (m.flags & 1) { m.uv.resize(m.nv * 2); rd(f, m.uv.data(), m.uv.size()); }
    m.f.resize(m.nf * 3); rd(f, m.f.data(), m.f.size());
    if (m.flags & 2) { m.bi.resize(m.nv); m.bw.resize(m.nv); rd(f, m.bi.data(), m.nv); rd(f, m.bw.data(), m.nv); }
  }
  stats.resize(rd1<uint32_t>(f)); for (auto& s : stats) { s.m = rd1<uint32_t>(f); rd(f, s.M.a, 12); }
  sways.resize(rd1<uint32_t>(f)); for (auto& s : sways) { s.m = rd1<uint32_t>(f); rd(f, s.M.a, 12); rd(f, s.P, 16); }
  rigids.resize(rd1<uint32_t>(f)); for (auto& r : rigids) { r.m = rd1<uint32_t>(f); r.M.resize(F); rd(f, r.M.data(), F); }
  arms.resize(rd1<uint32_t>(f)); for (auto& a : arms) { a.nb = rd1<uint32_t>(f); a.M.resize((size_t)F * a.nb); rd(f, a.M.data(), a.M.size()); }
  skins.resize(rd1<uint32_t>(f)); for (auto& s : skins) { s.m = rd1<uint32_t>(f); s.a = rd1<uint32_t>(f); }
  ltracks.resize(rd1<uint32_t>(f)); for (auto& l : ltracks) { l.type = rd1<uint32_t>(f); l.P.resize(F); rd(f, l.P.data(), F); }
  nflame = rd1<uint32_t>(f); for (int i = 0; i < nflame; i++) { flameTracks[i].resize(F); rd(f, flameTracks[i].data(), F); }
  camT.resize(F); rd(f, camT.data(), F); envT.resize(F); rd(f, envT.data(), F);
  fclose(f);
}

// ------------------------------------------------------------------ 几何
void push(Geo& g, const Mesh& m, const M34& M, const vector<V>* P = nullptr, const vector<V>* N = nullptr) {
  uint32_t off = g.p.size();
  V i = M.mul({1, 0, 0}, 0), j = M.mul({0, 1, 0}, 0), k = M.mul({0, 0, 1}, 0); float s = 1.f / max(1e-12f, dot(i, i));
  for (int a = 0; a < m.nv; a++) {
    V p = P ? (*P)[a] : M.mul(m.p[a]); V n = N ? (*N)[a] : unit((i * m.n[a].x + j * m.n[a].y + k * m.n[a].z) * s);
    g.p.push_back(p); g.n.push_back(n);
    g.alb.push_back(srgb2lin(V{m.c[a][0] / 255.f, m.c[a][1] / 255.f, m.c[a][2] / 255.f})); g.aux.push_back(m.c[a][3]);
    if (m.flags & 1) { g.uv.push_back(m.uv[2 * a]); g.uv.push_back(m.uv[2 * a + 1]); } else { g.uv.push_back(0); g.uv.push_back(0); }
  }
  for (int t = 0; t < m.nf; t++) { g.f.push_back(off + m.f[3 * t]); g.f.push_back(off + m.f[3 * t + 1]); g.f.push_back(off + m.f[3 * t + 2]); g.kind.push_back(m.kind); g.tex.push_back(m.tex); }
}
void commit(Geo& g, bool fast) {
  if (g.scene) rtcReleaseScene(g.scene);
  g.scene = rtcNewScene(dev);
  if (g.f.empty()) { rtcCommitScene(g.scene); return; }
  g.p.reserve(g.p.size() + 1); g.p.push_back(ZERO); g.p.pop_back();
  RTCGeometry geo = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
  if (fast) { rtcSetSceneBuildQuality(g.scene, RTC_BUILD_QUALITY_LOW); rtcSetGeometryBuildQuality(geo, RTC_BUILD_QUALITY_LOW); }
  rtcSetSharedGeometryBuffer(geo, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, g.p.data(), 0, 12, g.p.size());
  rtcSetSharedGeometryBuffer(geo, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, g.f.data(), 0, 12, g.f.size() / 3);
  rtcCommitGeometry(geo); rtcAttachGeometry(g.scene, geo); rtcReleaseGeometry(geo); rtcCommitScene(g.scene);
  if (rtcGetDeviceError(dev)) { fprintf(stderr, "embree error\n"); exit(1); }
}
struct Hit { bool ok = false; bool dyn = false; float t = 1e30f; uint32_t prim; float u, v; };
inline Hit trace1(RTCScene s, V o, V d, float tn, float tf) {
  RTCRayHit rh; rh.ray.org_x = o.x; rh.ray.org_y = o.y; rh.ray.org_z = o.z; rh.ray.dir_x = d.x; rh.ray.dir_y = d.y; rh.ray.dir_z = d.z;
  rh.ray.tnear = tn; rh.ray.tfar = tf; rh.ray.mask = ~0u; rh.ray.flags = 0; rh.ray.time = 0; rh.hit.geomID = RTC_INVALID_GEOMETRY_ID;
  rtcIntersect1(s, &rh); Hit h; if (rh.hit.geomID != RTC_INVALID_GEOMETRY_ID) { h.ok = true; h.t = rh.ray.tfar; h.prim = rh.hit.primID; h.u = rh.hit.u; h.v = rh.hit.v; } return h;
}
inline Hit trace(V o, V d, float tn = 1e-3f, float tf = 1e30f) {
  Hit a = trace1(S.scene, o, d, tn, tf); Hit b = trace1(D.scene, o, d, tn, a.ok ? a.t : tf); if (b.ok) { b.dyn = true; return b; } return a;
}
inline bool occ1(RTCScene s, V o, V d, float tn, float tf) {
  RTCRay r; r.org_x = o.x; r.org_y = o.y; r.org_z = o.z; r.dir_x = d.x; r.dir_y = d.y; r.dir_z = d.z; r.tnear = tn; r.tfar = tf; r.mask = ~0u; r.flags = 0; r.time = 0;
  rtcOccluded1(s, &r); return r.tfar < 0;
}
inline bool occluded(V o, V d, float tf, bool dynToo = true) { return occ1(S.scene, o, d, 1e-3f, tf) || (dynToo && occ1(D.scene, o, d, 1e-3f, tf)); }

// ------------------------------------------------------------------ 每帧更新
void setFrame(int f) {
  T = envT[f][12]; env = envT[f];
  lights.clear();
  for (auto& lt : ltracks) {
    auto& P = lt.P[f]; Light L{}; L.type = lt.type;
    if (lt.type == 0) { L.pos = {P[0], P[1], P[2]}; L.rad = P[3]; L.col = {P[4], P[5], P[6]}; L.ch = (int)P[8]; }
    if (lt.type == 1) { L.pos = {P[0], P[1], P[2]}; L.u = {P[3], P[4], P[5]}; L.v = {P[6], P[7], P[8]}; L.L = {P[9], P[10], P[11]}; L.ch = (int)P[12]; L.window = P[13] > .5f; L.T = P[14]; }
    if (lt.type == 2) { L.dir = unit(V{P[0], P[1], P[2]}); L.ang = P[3]; L.col = {P[4], P[5], P[6]}; L.ch = (int)P[8]; }
    lights.push_back(L);
  }
  flames.clear();
  for (int i = 0; i < nflame; i++) { auto& P = flameTracks[i][f]; flames.push_back({{P[0], P[1], P[2]}, P[3], P[4], P[5], P[6], P[7], P[8], P[9], (int)P[10]}); }
  auto& c = camT[f]; pcam = cam; cam.pos = {c[0], c[1], c[2]}; cam.d = unit(V{c[3], c[4], c[5]}); V up = unit(V{c[6], c[7], c[8]});
  cam.r = unit(cross(cam.d, up)); cam.u = cross(cam.r, cam.d); cam.focal = c[9]; cam.sensor = c[10]; cam.focus = c[11]; cam.fstop = c[12]; cam.shot = (int)c[13];
  cam.f = W * cam.focal / cam.sensor; pixA = 1.f / cam.f;
  // 动态几何
  D.clear();
  for (auto& s : skins) {
    auto& m = meshes[s.m]; auto& a = arms[s.a]; const M34* B = &a.M[(size_t)f * a.nb];
    vector<V> P(m.nv), N(m.nv);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m.nv; i++) {
      V p = ZERO, n = ZERO; float ws = 0;
      for (int k = 0; k < 4; k++) { float w = m.bw[i][k] / 255.f; if (w <= 0) continue; const M34& M = B[m.bi[i][k]]; p += M.mul(m.p[i]) * w; n += M.mul(m.n[i], 0) * w; ws += w; }
      P[i] = ws > 0 ? p / ws : m.p[i]; N[i] = unit(n);
    }
    M34 I{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}}; push(D, m, I, &P, &N);
  }
  for (auto& r : rigids) push(D, meshes[r.m], r.M[f]);
  for (auto& s : sways) {
    { V anc0 = {s.P[0], s.P[1], s.P[2]}; if (cam.pos.x > 200.f && anc0.x < 200.f) continue; }  // 镜头在他日西窗时，巴山的植物不摆、不进动态 BVH
    auto& m = meshes[s.m]; vector<V> P(m.nv), N(m.nv); V anc = {s.P[0], s.P[1], s.P[2]}; float amp = s.P[5], fl = s.P[6], fr = s.P[7], ph = s.P[4];
    V wind = {env[2], env[3], 0}; float wl = len(wind) + 1e-4f; V wd = wind / wl;
    for (int i = 0; i < m.nv; i++) {
      V p = s.M.mul(m.p[i]); float w = m.c[i][3] / 255.f; float d = len(p - anc);
      float g = sinf(6.2832f * fr * T + ph + d * 1.7f) * .6f + vnoise3(T * 1.3f + ph, d * 2.f, ph, 7) * .8f;
      float flut = vnoise3(p.x * 3.f, p.y * 3.f, T * 9.f + ph * 3, 11) * env[0];
      V off = wd * (amp * g * w * min(1.f, wl)) + UP * (fl * flut * w);
      P[i] = p + off; N[i] = unit(s.M.mul(m.n[i], 0));
    }
    M34 I{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}}; push(D, m, I, &P, &N);
  }
  commit(D, true);
  // 窗光：窗纸内侧受烛光照度 → 外侧亮度（含人影遮挡）
  for (auto& L : lights) if (L.type == 1 && L.window) {
    V n = unit(cross(L.u, L.v)); V sum = ZERO; int cnt = 0;
    for (int a = 0; a < 6; a++) for (int b = 0; b < 4; b++) {
      V p = L.pos + L.u * ((a + .5f) / 6 * 2 - 1) + L.v * ((b + .5f) / 4 * 2 - 1);
      for (auto& C : lights) if (C.type == 0) {
        V dl = C.pos - p; float dd = len(dl); V l = dl / dd; float c = -dot(l, n); if (c <= 0) continue;
        if (!occluded(p - n * .01f, l, dd - C.rad)) sum += C.col * (c / (dd * dd));
      }
      cnt++;
    }
    L.L = sum * (L.T / (3.14159f * cnt));
  }
}

// ------------------------------------------------------------------ 烘焙：天空可见度、各光源直射几何项 G、一次反弹 H
string bakeName;
void bake(int q) {
  size_t nv = S.p.size(); S.ao.assign(nv, 1); for (int c = 0; c < NCH; c++) { S.G[c].assign(nv, 0); S.H[c].assign(nv, ZERO); }
  setFrame(0);
  // 每个烘焙通道取最亮的一帧的光源参数
  vector<Light> ref(NCH); vector<bool> has(NCH, false); vector<float> best(NCH, -1);
  for (int f = 0; f < F; f += 6) {
    for (size_t li = 0; li < ltracks.size(); li++) {
      auto& P = ltracks[li].P[f]; int ty = ltracks[li].type; int ch = (int)P[ty == 1 ? 12 : 8]; if (ch < 0 || ch >= NCH) continue;
      float e = ty == 1 ? 1.f + P[14] : P[4] + P[5] + P[6];
      if (e > best[ch]) { best[ch] = e; Light L{}; L.type = ty; L.ch = ch;
        if (ty == 0) { L.pos = {P[0], P[1], P[2]}; L.rad = P[3]; }
        if (ty == 1) { L.pos = {P[0], P[1], P[2]}; L.u = {P[3], P[4], P[5]}; L.v = {P[6], P[7], P[8]}; }
        if (ty == 2) { L.dir = unit(V{P[0], P[1], P[2]}); L.ang = P[3]; L.pos = {P[9], P[10], P[11]}; L.rad = P[12]; }
        ref[ch] = L; has[ch] = true; }
    }
  }
  FILE* fc = fopen(bakeName.c_str(), "rb");
  if (fc) {
    size_t ok = fread(S.ao.data(), 4, nv, fc) == nv; for (int c = 0; c < NCH; c++) { ok &= fread(S.G[c].data(), 4, nv, fc) == nv; ok &= fread(S.H[c].data(), 12, nv, fc) == nv; }
    fclose(fc); if (ok) { logt("bake cache"); return; }
  }
  int nao = q == 0 ? 6 : q == 1 ? 16 : 32;
  #pragma omp parallel for schedule(dynamic, 1024)
  for (size_t i = 0; i < nv; i++) {
    V p = S.p[i], n = S.n[i]; int lit = 0; Rng r{(uint32_t)hash1(i * 7 + 1)};
    for (int s = 0; s < nao; s++) { V d = cosdir(n, (s + r.next()) / nao, r.next()); lit += !occ1(S.scene, p + n * .004f, d, 1e-3f, 60.f); }
    S.ao[i] = lit / (float)nao;
    for (int c = 0; c < NCH; c++) if (has[c]) {
      auto& L = ref[c]; float g = 0;
      if (L.type == 0) { V dl = L.pos - p; float dd = len(dl); if (dd > 14) continue; int ns = 4; for (int s = 0; s < ns; s++) { V q = L.pos + cosdir(unit(-dl), r.next(), r.next()) * (L.rad * .7f); V l = q - p; float d2 = dot(l, l), dl1 = sqrtf(d2); l = l / dl1; float cs = dot(l, n); if (cs <= 0) continue; if (!occ1(S.scene, p + n * .003f, l, 1e-3f, dl1 - L.rad)) g += cs / max(d2, .0025f); } g /= ns; }
      if (L.type == 1) { V ln = unit(cross(L.u, L.v)); float area = 4 * len(cross(L.u, L.v)); if (len(L.pos - p) > 18) continue; int ns = 12; for (int s = 0; s < ns; s++) { V q = L.pos + L.u * (r.next() * 2 - 1) + L.v * (r.next() * 2 - 1) + ln * .02f; V l = q - p; float d2 = dot(l, l), dl1 = sqrtf(d2); l = l / dl1; float cs = dot(l, n), cl = dot(-l, ln); if (cs <= 0 || cl <= 0) continue; if (!occ1(S.scene, p + n * .003f, l, 1e-3f, dl1 - .03f)) g += cs * cl / d2; } g *= area / ns; }
      if (L.type == 2) { if (L.rad > 0 && len(p - L.pos) > L.rad) continue; int ns = 3; for (int s = 0; s < ns; s++) { V l = unit(L.dir + cosdir(L.dir, r.next(), r.next()) * L.ang); float cs = dot(l, n); if (cs <= 0) continue; if (!occ1(S.scene, p + n * .003f, l, 1e-3f, 200.f)) g += cs; } g /= ns; }
      S.G[c][i] = g;
    }
  }
  logt("bake direct");
  int nind = q == 0 ? 8 : q == 1 ? 24 : 48;
  #pragma omp parallel for schedule(dynamic, 512)
  for (size_t i = 0; i < nv; i++) {
    bool any = false; for (int c = 0; c < NCH; c++) if (has[c]) { if ((ref[c].type == 2 && (ref[c].rad <= 0 || len(ref[c].pos - S.p[i]) < ref[c].rad)) || (ref[c].type == 0 && len(ref[c].pos - S.p[i]) < 12) || (ref[c].type == 1 && len(ref[c].pos - S.p[i]) < 16)) any = true; }
    if (!any) continue;
    V p = S.p[i], n = S.n[i]; Rng r{(uint32_t)hash1(i * 13 + 5)}; V acc[NCH]; for (auto& a : acc) a = ZERO;
    for (int s = 0; s < nind; s++) {
      V d = cosdir(n, (s + r.next()) / nind, r.next()); Hit h = trace1(S.scene, p + n * .004f, d, 1e-3f, 40.f); if (!h.ok) continue;
      uint32_t a = S.f[3 * h.prim], b = S.f[3 * h.prim + 1], c3 = S.f[3 * h.prim + 2]; float w = 1 - h.u - h.v;
      V al = S.alb[a] * w + S.alb[b] * h.u + S.alb[c3] * h.v; if (S.kind[h.prim] == K_WINDOW) al = al * .6f;
      for (int c = 0; c < NCH; c++) if (has[c]) acc[c] += al * (S.G[c][a] * w + S.G[c][b] * h.u + S.G[c][c3] * h.v);
    }
    for (int c = 0; c < NCH; c++) S.H[c][i] = acc[c] / (float)nind;
  }
  logt("bake bounce");
  FILE* fo = fopen(bakeName.c_str(), "wb"); if (fo) { fwrite(S.ao.data(), 4, nv, fo); for (int c = 0; c < NCH; c++) { fwrite(S.G[c].data(), 4, nv, fo); fwrite(S.H[c].data(), 12, nv, fo); } fclose(fo); }
}
// 光源通道当前强度（RGB），给烘焙项乘
V chanI(int c) {
  V s = ZERO; for (auto& L : lights) if (L.ch == c) { if (L.type == 0) s += L.col; if (L.type == 1) s += L.L; if (L.type == 2) s += L.col; } return s;
}

// ------------------------------------------------------------------ 天空、雾
V sky(V d) {
  float z = max(-.05f, d.z); V zen = {env[4], env[5], env[6]}, hor = {env[16], env[17], env[18]};
  V c = mix(hor, zen, sqrtf(sat(z * 1.6f)));
  if (env[7] < .5f) { // 雨夜：低云
    float u = d.x / (z + .12f), v = d.y / (z + .12f);
    float cl = fbm3(u * .9f + T * .03f, v * .9f, T * .02f, 3, 5);
    c = c * (.75f + .6f * cl);
  } else { // 晴夜：月与星
    V md = unit(V{env[20], env[21], env[22]}); float a = dot(d, md);
    c += V{.9f, .95f, 1.f} * (env[23] * sm(.99993f, .99996f, a) * 60.f) + V{.25f, .3f, .4f} * (powf(sat(a), 400.f) * 1.2f + powf(sat(a), 24.f) * .08f) * env[23];
    if (z > .02f) { int i = (int)floorf(d.x * 900), j = (int)floorf(d.y * 900), k = (int)floorf(d.z * 900); uint32_t h = hash3(i, j, k); if ((h & 1023) < 3) c += ONE * (env[25] * (.3f + (h >> 12 & 255) / 255.f)); }
    float cl = fbm3(d.x / (z + .1f) * 1.3f, d.y / (z + .1f) * 1.3f, 3.1f, 9, 4); c = c * (.9f + .2f * cl);
  }
  return c;
}
V fog(V c, V o, V d, float t) {
  float dens = env[11]; if (dens <= 0) return c; float hz = max(.5f, env[26]);
  // 高度雾：指数随高度衰减的解析积分
  float a = dens * hz * (expf(-max(0.f, o.z) / hz) - expf(-max(0.f, o.z + d.z * t) / hz)) / (fabsf(d.z) > 1e-4f ? d.z : 1e-4f);
  if (fabsf(d.z) < 1e-3f) a = dens * expf(-max(0.f, o.z) / hz) * t;
  float tr = expf(-max(0.f, a)); V fc = {env[8], env[9], env[10]};
  // 窗光的散射（无阴影近似）
  V ins = ZERO;
  for (auto& L : lights) if (L.type == 1 && L.window) {
    V n = unit(cross(L.u, L.v)); float tc = max(0.f, dot(L.pos - o, d)); if (tc > t) tc = t; V q = o + d * tc; float dd = len(q - L.pos);
    float area = 4 * len(cross(L.u, L.v)); float fac = max(0.f, dot(unit(q - L.pos), n));
    ins += L.L * (area * fac / (dd * dd + .3f)) * (.6f + .4f * max(0.f, dot(d, unit(q - L.pos))));
  }
  return c * tr + (fc + ins * .12f) * (1 - tr);
}

// ------------------------------------------------------------------ 烛焰（体积发光）
V flameColor(float h, float s, float smoky, float bright) {
  // h: 0 底 → 1 顶；s: 0 中轴 → 1 边缘
  float blue = sm(.16f, .0f, h) * sm(1.f, .55f, s);
  float body = sm(.02f, .2f, h) * sm(1.05f, .25f, s);
  float core = sm(.45f, .1f, h) * sm(.38f, .0f, s); // 焰心较暗
  V c = V{1.f, .62f, .24f} * body * (1 - .55f * core) * (1.f + .7f * sm(.15f, .5f, h) * sm(.7f, .2f, s));
  c = mix(c, V{1.f, .42f, .12f} * .85f, sm(.55f, 1.f, h) * (.6f + .4f * smoky));
  c += V{.18f, .28f, 1.f} * (blue * .35f);
  return c * bright;
}
V flameAlong(V o, V d, float tmax) {
  V acc = ZERO;
  for (auto& fl : flames) {
    if (fl.bright <= 0) continue;
    float H = fl.h, Wd = fl.w; V c0 = fl.base + V{0, 0, H * .5f}; float R = H * .6f + Wd;
    V oc = o - c0; float b = dot(oc, d), cc = dot(oc, oc) - R * R, disc = b * b - cc; if (disc < 0) continue;
    float sq_ = sqrtf(disc), ta = max(0.f, -b - sq_), tb = min(tmax, -b + sq_); if (tb <= ta) continue;
    int N = 28; float dt = (tb - ta) / N; V sum = ZERO;
    for (int k = 0; k < N; k++) {
      float t = ta + (k + .5f) * dt; V p = o + d * t; float h = (p.z - fl.base.z) / H; if (h < -.05f || h > 1.15f) continue;
      float hh = sat(h);
      float sway = hh * hh; V axis = fl.base + V{fl.sx * sway, fl.sy * sway, 0};
      float wob = vnoise3(h * 3.f - T * 7.f, T * 2.f, 1.3f, 21) * .12f * hh;
      float rad = Wd * powf(sinf(3.14159f * powf(sat(h * .97f + .03f), .62f)), .85f) * (1 + wob) + 1e-5f;
      float dx = p.x - axis.x, dy = p.y - axis.y; float s = sqrtf(dx * dx + dy * dy) / rad;
      if (s > 1.2f) continue;
      sum += flameColor(hh, s, fl.smoky, fl.bright) * sm(1.2f, .85f, s) * sm(-.05f, .04f, h) * sm(1.15f, .95f, h);
    }
    acc += sum * (dt / (Wd * .9f));
    // 烟：未剪的烛花上方一缕细烟
    if (fl.smoky > .05f) {
      for (int k = 0; k < 12; k++) {}
    }
  }
  return acc;
}
// 烛焰对周围物体的近距离贡献已由球光源给出

// ------------------------------------------------------------------ 雨
float rainFloorAt(float x, float y);
vector<float> rainHF; float rfx0, rfy0, rfc; int rfn = 0, rfm = 0;
float rainFloorAt(float x, float y) {
  if (!rfn) return -1e9f; int i = (int)floorf((x - rfx0) / rfc), j = (int)floorf((y - rfy0) / rfc); if (i < 0 || j < 0 || i >= rfn || j >= rfm) return -1e9f; return rainHF[j * rfn + i];
}
void bakeRainFloor() {
  // 自上而下的最高表面：雨落在它上面，屋檐下、室内无雨
  // 只在今夜·巴山（原点附近 ±80 米）下雨
  rfc = .1f; rfx0 = -80; rfy0 = -80; rfn = rfm = 1600;
  rainHF.assign((size_t)rfn * rfm, -1e9f);
  #pragma omp parallel for schedule(dynamic, 16)
  for (int j = 0; j < rfm; j++) for (int i = 0; i < rfn; i++) {
    V o = {rfx0 + (i + .5f) * rfc, rfy0 + (j + .5f) * rfc, 200}; Hit h = trace1(S.scene, o, {0, 0, -1}, 0, 400); rainHF[(size_t)j * rfn + i] = h.ok ? 200 - h.t : -1e9f;
  }
  logt("rain floor");
}
V lightAt(V p) { // 雨滴处的光（无阴影）：烛光、窗光、天光
  V s = V{env[4], env[5], env[6]} * 1.2f;
  for (auto& L : lights) {
    if (L.type == 0) { float d2 = dot(L.pos - p, L.pos - p); s += L.col * (1.f / (d2 + .01f)); }
    if (L.type == 1) { V n = unit(cross(L.u, L.v)); V dl = p - L.pos; float d2 = dot(dl, dl); float c = max(0.f, dot(dl, n) / sqrtf(d2 + 1e-6f)); s += L.L * (4 * len(cross(L.u, L.v)) * c / (d2 + .05f)); }
    if (L.type == 2) s += L.col * .3f;
  }
  return s;
}
// 返回沿视线 [0,tmax] 的雨滴合成：col = col*(1-a) + c
void rainAlong(V o, V d, float tmax, V& add, float& keep) {
  add = ZERO; keep = 1; float dens = env[0]; if (dens <= 0) return;
  float v = env[1], C = .3f; V vel = {env[2], env[3], -v}; float sh = 1.f / 48; V seg = vel * (sh * .5f);
  V Sft = {-env[2] * T, -env[3] * T, v * T}; V of = o + Sft; // 下落坐标系
  float tm = min(tmax, 16.f); if (tm <= .05f) return;
  // 三维 DDA
  int ix = (int)floorf(of.x / C), iy = (int)floorf(of.y / C), iz = (int)floorf(of.z / C);
  int sx = d.x > 0 ? 1 : -1, sy = d.y > 0 ? 1 : -1, sz = d.z > 0 ? 1 : -1;
  auto nb = [&](float p, float dd, int i, int s) { float b = (i + (s > 0)) * C; return fabsf(dd) < 1e-9f ? 1e30f : (b - p) / dd; };
  float tx = nb(of.x, d.x, ix, sx), ty = nb(of.y, d.y, iy, sy), tz = nb(of.z, d.z, iz, sz);
  float dx = fabsf(C / (fabsf(d.x) + 1e-12f)), dy = fabsf(C / (fabsf(d.y) + 1e-12f)), dz = fabsf(C / (fabsf(d.z) + 1e-12f));
  float t = 0; int guard = 0;
  while (t < tm && guard++ < 400) {
    uint32_t h0 = hash3(ix, iy, iz);
    for (int k = 0; k < 3; k++) {
      uint32_t h = hash1(h0 + k * 0x9e3779b9u);
      if ((h & 0xffff) / 65535.f > dens * (k == 0 ? 1.f : k == 1 ? .7f : .4f)) continue;
      V c = {(ix + .1f + .8f * rnd(h + 1)) * C, (iy + .1f + .8f * rnd(h + 2)) * C, (iz + .28f + .44f * rnd(h + 3)) * C};
      V cw = c - Sft; // 世界坐标
      if (cw.z < rainFloorAt(cw.x, cw.y)) continue;
      // 视线与雨丝线段的最近点：min |w0 + d t - B s|
      V A0 = cw - seg, B = seg * 2.f, w0 = o - A0; float bB = dot(d, B), cB = dot(B, B), dw = dot(d, w0), eB = dot(B, w0);
      float den = cB - bB * bB; float s = den > 1e-12f ? sat((eB - bB * dw) / den) : 0; float tt = bB * s - dw;
      if (tt <= .05f || tt >= tmax) continue;
      V q = w0 + d * tt - B * s; float dist = len(q);
      float r = .0011f * (1 + .4f * rnd(h + 4)), fp = tt * pixA * .7f;
      float cov = min(1.f, r / max(fp, 1e-5f)) * sat(1 - dist / max(fp + r, 1e-5f));
      if (cov <= 0) continue;
      V pw = o + d * tt; V Lr = lightAt(pw);
      // 背光时更亮（前向散射）
      float fwd = 0; for (auto& L : lights) if (L.type != 2) { V ld = unit((L.type == 0 ? L.pos : L.pos) - pw); fwd = max(fwd, dot(d, -ld)); }
      V cd = Lr * (.06f + .5f * powf(sat(-fwd), 6.f) + .08f);
      float al = cov * .55f;
      add += cd * (al * keep); keep *= (1 - al * .5f);
    }
    if (tx < ty && tx < tz) { t = tx; tx += dx; ix += sx; } else if (ty < tz) { t = ty; ty += dy; iy += sy; } else { t = tz; tz += dz; iz += sz; }
  }
}
// 水面涟漪法线：雨点落下产生的环形波
V ripples(V p, float strength) {
  float C = .12f; int i0 = (int)floorf(p.x / C), j0 = (int)floorf(p.y / C); float hx = 0, hy = 0;
  for (int i = i0 - 1; i <= i0 + 1; i++) for (int j = j0 - 1; j <= j0 + 1; j++) {
    uint32_t h = hash3(i, j, 77); float per = .55f + .5f * rnd(h); float ph = rnd(h + 1) * per; float tt = T + ph; int ev = (int)floorf(tt / per); float age = tt - ev * per;
    uint32_t he = hash1(h ^ (ev * 2654435761u)); if (rnd(he + 7) > env[0] * 1.2f) continue;
    float cx = (i + rnd(he + 2)) * C, cy = (j + rnd(he + 3)) * C; float dx = p.x - cx, dy = p.y - cy; float r = sqrtf(dx * dx + dy * dy) + 1e-5f;
    float front = .22f * age + .004f; float k = 140.f; float w = r - front;
    float amp = expf(-age * 3.2f) * sm(.05f, 0.f, fabsf(w) - .004f) * sm(.13f, .02f, r);
    float dh = cosf(w * k) * k * amp * .0016f;
    hx += dh * dx / r; hy += dh * dy / r;
  }
  // 细碎的风纹
  hx += .02f * vnoise3(p.x * 9, p.y * 9, T * .8f, 3); hy += .02f * vnoise3(p.x * 9 + 5, p.y * 9, T * .8f, 4);
  return unit(V{-hx * strength, -hy * strength, 1});
}

// ------------------------------------------------------------------ 着色
struct SurfP { V p, n, ng, alb; int kind; uint8_t aux; float u, v; bool dyn; uint32_t prim; float ao; V ind; float wet; };
SurfP surf(const Hit& h, V o, V d) {
  Geo& g = h.dyn ? D : S; SurfP s; uint32_t a = g.f[3 * h.prim], b = g.f[3 * h.prim + 1], c = g.f[3 * h.prim + 2]; float w = 1 - h.u - h.v;
  s.p = o + d * h.t; s.n = unit(g.n[a] * w + g.n[b] * h.u + g.n[c] * h.v); s.ng = unit(cross(g.p[b] - g.p[a], g.p[c] - g.p[a]));
  s.alb = g.alb[a] * w + g.alb[b] * h.u + g.alb[c] * h.v; s.kind = g.kind[h.prim]; s.aux = g.aux[a]; s.dyn = h.dyn; s.prim = h.prim;
  s.u = g.uv[2 * a] * w + g.uv[2 * b] * h.u + g.uv[2 * c] * h.v; s.v = g.uv[2 * a + 1] * w + g.uv[2 * b + 1] * h.u + g.uv[2 * c + 1] * h.v;
  int tx = g.tex[h.prim]; if (tx >= 0) s.alb = s.alb * texs[tx].get(s.u, s.v);
  if (dot(s.ng, d) > 0) s.ng = -s.ng; if (dot(s.n, s.ng) < 0) s.n = s.n - s.ng * (2 * dot(s.n, s.ng));
  if (s.kind == K_SKIN) { float k = 1600.f; V q = s.p * k; V pn = {vnoise3(q.x, q.y, q.z, 5), vnoise3(q.x + 31, q.y, q.z, 6), vnoise3(q.x, q.y + 17, q.z, 7)}; s.n = unit(s.n + pn * .07f); }
  s.ao = 1; s.ind = ZERO;
  if (!h.dyn) { s.ao = S.ao[a] * w + S.ao[b] * h.u + S.ao[c] * h.v; for (int k = 0; k < NCH; k++) { V I = chanI(k); if (I.x + I.y + I.z <= 0) continue; s.ind += (S.H[k][a] * w + S.H[k][b] * h.u + S.H[k][c] * h.v) * I; } }
  s.wet = 0;
  if (MATS[s.kind].wetable > 0 && env[13] > 0 && !h.dyn) {
    // 露天、朝上的面才湿；屋檐下按雨地面高度判断
    float rf = rainFloorAt(s.p.x, s.p.y); bool open = s.p.z >= rf - .05f;
    float up = sm(.2f, .8f, s.n.z);
    s.wet = env[13] * MATS[s.kind].wetable * (open ? (.35f + .65f * up) : .12f);
    if (s.kind == K_STONE || s.kind == K_EARTH || s.kind == K_TILE) { // 积水：低洼处
      float pud = fbm3(s.p.x * 1.3f, s.p.y * 1.3f, 0, 41, 3); s.wet = min(1.f, s.wet + sm(.05f, .25f, pud) * up * (open ? 1.f : 0.f) * env[13] * sm(60.f, 30.f, hypotf(s.p.x, s.p.y)));
    }
    if (s.p.x < 200.f) s.wet *= 1.f - .8f * sm(16.f, 45.f, hypotf(s.p.x, s.p.y));   // 院外坡上有草木覆盖，不成镜面
    if (s.kind == K_LEAF) s.wet = min(s.wet, .3f);   // 湿叶只发暗，不当镜子
  }
  return s;
}
float ggx(float nh, float a) { float a2 = a * a, d = nh * nh * (a2 - 1) + 1; return a2 / (3.14159f * d * d); }
inline float schlick(float f0, float c) { return f0 + (1 - f0) * powf(1 - c, 5); }
V secondaryShade(V o, V d, int depth);
V windowEmit(const SurfP& s, V d);

// 直接光：每个光源一个阴影样本
V direct(const SurfP& s, V d, Rng& r, bool cheap) {
  const MatP& M = MATS[s.kind]; V out = ZERO; V vdir = -d; float rough = M.rough; float f0 = M.f0;
  if (s.wet > 0) { rough = mix(rough, .06f, sm(.2f, .9f, s.wet)); f0 = mix(f0, .02f, s.wet); }
  V alb = s.alb * (1 - .45f * s.wet);
  bool metal = s.kind == K_IRON || s.kind == K_BRONZE;
  for (auto& L : lights) {
    V l; float dist, E; V col;
    if (L.type == 0) { if (L.col.x + L.col.y + L.col.z <= 0) continue; V q = L.pos + cosdir(unit(s.p - L.pos), r.next(), r.next()) * (L.rad * .8f); V dl = q - s.p; float d2 = dot(dl, dl); dist = sqrtf(d2); l = dl / dist; E = 1.f / max(d2, .0004f); col = L.col; }
    else if (L.type == 1) { if (L.L.x + L.L.y + L.L.z <= 0) continue; V ln = unit(cross(L.u, L.v)); V q = L.pos + L.u * (r.next() * 2 - 1) + L.v * (r.next() * 2 - 1) + ln * .02f; V dl = q - s.p; float d2 = dot(dl, dl); dist = sqrtf(d2) - .03f; l = dl / sqrtf(d2); float cl = dot(-l, ln); if (cl <= 0) continue; E = cl * 4 * len(cross(L.u, L.v)) / d2; col = L.L; }
    else { if (L.col.x + L.col.y + L.col.z <= 0) continue; l = unit(L.dir + cosdir(L.dir, r.next(), r.next()) * L.ang); dist = 300; E = 1; col = L.col; }
    float nl = dot(s.n, l); float wrapR = 0, wrapG = 0, wrapB = 0;
    bool sss = s.kind == K_SKIN; bool thin = s.kind == K_LEAF || s.kind == K_LOTUS || s.kind == K_WINDOW || s.kind == K_LETTER;
    if (sss) { wrapR = .32f; wrapG = .14f; wrapB = .1f; }
    if (nl <= -.45f && !thin && !(s.aux > 0 && sss)) continue;
    if (dot(s.ng, l) < -.2f && !thin && !sss) continue;
    V po = s.p + s.ng * (dot(s.ng, l) > 0 ? .0015f : -.0015f) + s.ng * .0005f;
    if (occluded(po, l, dist - (L.type == 0 ? L.rad : 0), !cheap)) continue;
    V diff;
    if (sss) diff = V{sat((nl + wrapR) / (1 + wrapR)), sat((nl + wrapG) / (1 + wrapG)), sat((nl + wrapB) / (1 + wrapB))} * (1.f / 3.14159f);
    else if (thin) diff = ONE * (max(0.f, nl) / 3.14159f) + ONE * (max(0.f, -nl) * M.trans / 3.14159f);
    else diff = ONE * (max(0.f, nl) / 3.14159f);
    if (sss && s.aux > 0) diff += V{1.f, .32f, .18f} * (s.aux / 255.f * max(0.f, -nl) * .12f);
    V c = alb * diff * (metal ? .15f : 1.f);
    if (nl > 0) { V hv = unit(l + vdir); float nh = max(0.f, dot(s.n, hv)); float a = max(.02f, rough * rough); if (L.type == 0) a = min(1.f, a + L.rad / (2 * max(.05f, dist)));
      float F = schlick(f0, max(0.f, dot(hv, vdir))); float spec = ggx(nh, a) * F * nl / max(.15f, 4 * max(.05f, dot(s.n, vdir)));
      c += (metal ? alb : ONE) * spec * (metal ? 3.f : 1.f);
      if (M.sheen > 0) c += alb * (M.sheen * powf(1 - max(0.f, dot(s.n, vdir)), 4.f) * nl * .6f);
    }
    if (s.kind == K_WAX && L.type == 0) c = c * sm(.012f, .06f, dist);
    out += c * col * E;
  }
  return out;
}
V ambient(const SurfP& s, V d, Rng& r, bool primary) {
  V skyE = V{env[4], env[5], env[6]} * 3.14159f; V alb = s.alb * (1 - .45f * s.wet);
  float vis = s.ao;
  if (s.dyn) {
    // 人物：一条余弦射线取周围的间接光，另一条短射线算接触遮蔽
    V acc = ZERO; int nI = primary ? 2 : 0;
    for (int k = 0; k < nI; k++) {
      V dd = cosdir(s.n, r.next(), r.next()); Hit h = trace(s.p + s.ng * .002f, dd, 1e-3f, 30.f);
      if (!h.ok) { acc += sky(dd) * 3.14159f; continue; }
      if (!h.dyn) { Geo& g = S; uint32_t a = g.f[3 * h.prim], b = g.f[3 * h.prim + 1], c = g.f[3 * h.prim + 2]; float w = 1 - h.u - h.v; V al = g.alb[a] * w + g.alb[b] * h.u + g.alb[c] * h.v; V E = ZERO;
        for (int ch = 0; ch < NCH; ch++) { V I = chanI(ch); if (I.x + I.y + I.z <= 0) continue; float G = g.G[ch][a] * w + g.G[ch][b] * h.u + g.G[ch][c] * h.v; V Hh_ = g.H[ch][a] * w + g.H[ch][b] * h.u + g.H[ch][c] * h.v; E += (Hh_ + ONE * G) * I; }
        float ao2 = g.ao[a] * w + g.ao[b] * h.u + g.ao[c] * h.v; E += skyE * ao2;
        V Lo = al * E / 3.14159f;
        if (g.kind[h.prim] == K_WINDOW) { SurfP s2 = surf(h, s.p, dd); Lo += windowEmit(s2, dd); }
        float lm = max(Lo.x, max(Lo.y, Lo.z)); if (lm > 1.5f) Lo = Lo * (1.5f / lm);
        acc += Lo; }
      else { SurfP s2 = surf(h, s.p, dd); V E = ZERO; for (auto& L : lights) if (L.type == 0) { V dl = L.pos - s2.p; float d2 = dot(dl, dl); E += L.col * (max(0.f, dot(s2.n, dl / sqrtf(d2))) / d2); } acc += s2.alb * E / 3.14159f; }
    }
    if (nI) return alb * acc / (float)nI;
    return alb * (skyE * .3f) / 3.14159f;
  }
  // 静态面：烘焙的一次反弹 + 天光，再乘动态物体造成的接触遮蔽
  float occd = 1;
  if (primary) { V dd = cosdir(s.n, r.next(), r.next()); if (occ1(D.scene, s.p + s.ng * .003f, dd, 1e-3f, .45f)) occd = .35f; }
  V e = s.ind + skyE * vis;
  return alb * e * (occd / 3.14159f);
}
V windowEmit(const SurfP& s, V d) {
  // 窗纸：法线朝外。从外面看到的是透过来的室内烛光（逐像素算，人影会印在窗纸上）
  V ext = ZERO; bool outside = dot(d, s.n) < 0; // 视线从外侧射向窗纸
  if (outside) {
    for (auto& L : lights) if (L.type == 0) {
      V dl = L.pos - s.p; float dd = len(dl); V l = dl / dd; if (dot(l, s.n) > 0) continue; // 光源在内侧
      if (dd > L.rad && occluded(s.p - s.n * .006f, l, dd - L.rad)) continue;
      ext += L.col * (-dot(l, s.n) / (dd * dd));
    }
    return ext * (MATS[K_WINDOW].trans / 3.14159f) * V{1.f, .86f, .66f};
  } else { // 从内侧看：透进来的天光或月光
    V skyE = V{env[4], env[5], env[6]} * 3.14159f * .5f;
    for (auto& L : lights) if (L.type == 2) skyE += L.col * max(0.f, dot(L.dir, s.n));
    return skyE * (MATS[K_WINDOW].trans * .5f / 3.14159f);
  }
}
V shadeSurf(const SurfP& s, V o, V d, Rng& r, int depth) {
  V c = ZERO;
  if (s.kind == K_GLOW) return s.alb * 4.f;
  if (s.kind == K_WATER) {
    V n = s.n; if (n.z > .7f) n = ripples(s.p, env[14] > 0 ? env[14] : 1.f);
    float co = max(0.f, -dot(n, d)); float Fr = schlick(.02f, co);
    V rd = reflect(d, n); if (rd.z < .01f) rd.z = .01f; rd = unit(rd);
    V refl = depth < 2 ? secondaryShade(s.p + s.ng * .002f, rd, depth + 1) : sky(rd);
    // 水下：浑浊的秋池，透出一点池底
    V under = V{.012f, .02f, .018f} * (env[4] * 10 + .3f) + s.ind * .02f;
    for (auto& L : lights) if (L.type == 1) under += L.L * .002f;
    c = mix(under, refl, min(1.f, Fr * 1.1f + .02f));
    return c;
  }
  c = direct(s, d, r, depth > 0) + ambient(s, d, r, depth == 0);
  if (s.kind == K_WINDOW) c += windowEmit(s, d);
  if (s.kind == K_WAX) { // 蜡体在火焰下方透亮
    for (auto& fl : flames) { float dd = len(s.p - (fl.base - V{0, 0, .004f})); float lat = sqrtf(sq(s.p.x - fl.base.x) + sq(s.p.y - fl.base.y)); c += V{1.f, .5f, .18f} * (fl.bright * .12f * expf(-dd / .006f)) * sm(.02f, .0f, fl.base.z - s.p.z) * sm(.016f, .008f, lat); }
  }
  if (s.kind == K_WICK) { for (auto& fl : flames) { float dd = len(s.p - fl.base); c += V{1.f, .3f, .05f} * (fl.bright * 1.5f * fl.ember * expf(-dd / .004f)); } }
  // 反射：湿面、漆、釉、眼、墨
  bool gloss = s.kind == K_LACQUER || s.kind == K_GLAZE || s.kind == K_EYE || s.kind == K_INK || s.kind == K_BRONZE || s.kind == K_IRON || s.kind == K_CORNEA || s.wet > .35f;
  if (gloss && depth < 1) {
    float rough = MATS[s.kind].rough; if (s.wet > .35f) rough = mix(rough, .03f, sm(.35f, 1.f, s.wet));
    V n = s.n; if (s.wet > .5f && s.n.z > .7f && env[0] > 0) n = ripples(s.p, .35f * env[14]);
    V rd = reflect(d, n); V t, b; basis(rd, t, b); float a = rough * rough * .6f; rd = unit(rd + (t * (r.next() - .5f) + b * (r.next() - .5f)) * a); if (dot(rd, s.ng) < 0) rd = reflect(rd, s.ng);
    float co = max(0.f, -dot(n, d)); float f0 = (s.kind == K_BRONZE || s.kind == K_IRON) ? .5f : .04f; float Fr = schlick(f0, co);
    if (s.wet > .35f) Fr = mix(Fr, schlick(.02f, co) * 1.4f + .03f, sm(.35f, 1.f, s.wet));
    V refl = secondaryShade(s.p + s.ng * .002f, rd, depth + 1);
    V tint = (s.kind == K_BRONZE || s.kind == K_IRON) ? s.alb * 1.6f : ONE;
    c = c * (1 - Fr * .5f) + refl * tint * Fr;
  }
  return c;
}
V secondaryShade(V o, V d, int depth) {
  Hit h = trace(o, d, 1e-3f, 300.f); V fl;
  if (!h.ok) { fl = flameAlong(o, d, 1e30f); return fog(sky(d), o, d, 300.f) + fl; }
  SurfP s = surf(h, o, d); Rng r{hash1((uint32_t)(h.prim * 31 + depth * 7 + (int)(T * 1000)))};
  V c;
  if (s.kind == K_WATER || s.kind == K_GLOW) c = shadeSurf(s, o, d, r, depth);
  else {
    // 便宜的二次着色：静态面用烘焙直射项，动态面算一次无阴影直射
    if (!s.dyn) { Geo& g = S; uint32_t a = g.f[3 * h.prim], b = g.f[3 * h.prim + 1], cc = g.f[3 * h.prim + 2]; float w = 1 - h.u - h.v; V Lo = ZERO;
      for (int ch = 0; ch < NCH; ch++) { V I = chanI(ch); if (I.x + I.y + I.z <= 0) continue; Lo += I * (g.G[ch][a] * w + g.G[ch][b] * h.u + g.G[ch][cc] * h.v); }
      c = s.alb * (1 - .4f * s.wet) * (Lo + s.ind + V{env[4], env[5], env[6]} * (3.14159f * s.ao)) / 3.14159f; }
    else { Rng r2{hash1(h.prim + 99)}; c = direct(s, d, r2, true) + s.alb * V{env[4], env[5], env[6]} * .3f; }
    if (s.kind == K_WINDOW) c += windowEmit(s, d);
    if (s.kind == K_WAX) for (auto& f : flames) { float dd = len(s.p - (f.base - V{0, 0, .004f})); c += V{1.f, .5f, .18f} * (f.bright * .9f * expf(-dd / .012f)); }
  }
  return fog(c, o, d, h.t) + flameAlong(o, d, h.t);
}

// ------------------------------------------------------------------ 帧
struct Px { V c; float z; };
vector<Px> cur, hist; vector<V> outv; vector<uint8_t> rgb; bool haveHist = false;
void renderFrame(int f, int pass, bool reset) {
  if (pass == 0) setFrame(f);
  float jx = rnd(f * 7 + pass * 131 + 1) - .5f, jy = rnd(f * 13 + pass * 71 + 2) - .5f;
  if (reset) { jx = jy = 0; }
  bool cut = !haveHist || reset || pcam.shot != cam.shot;
  #pragma omp parallel for schedule(dynamic, 2)
  for (int y = 0; y < Hh; y++) for (int x = 0; x < W; x++) {
    int i = y * W + x; Rng r{hash1(i * 9781u + f * 6271u + pass * 1013u)};
    float xx = x + .5f + jx - W * .5f, yy = Hh * .5f - (y + .5f + jy);
    V d = unit(cam.d * cam.f + cam.r * xx + cam.u * yy);
    Hit h = trace(cam.pos, d, 1e-3f, 1e30f); V c; float z;
    if (!h.ok) { c = fog(sky(d), cam.pos, d, 400.f); z = 1e4f; }
    else { SurfP s = surf(h, cam.pos, d); c = fog(shadeSurf(s, cam.pos, d, r, 0), cam.pos, d, h.t); z = h.dyn ? -h.t : h.t; }
    c += flameAlong(cam.pos, d, h.ok ? h.t : 1e30f);
    V ra; float keep; rainAlong(cam.pos, d, h.ok ? h.t : 1e30f, ra, keep); c = c * keep + ra;
    if (!(c.x == c.x)) c = ZERO;
    // 时间累积：按上一帧相机重投影
    float zz = fabsf(z);
    if (pass > 0) { c = mix(c, hist[i].c, pass / (pass + 1.f)); }
    else if (!cut && zz < 9e3f) {
      V wp = cam.pos + d * zz; V v = wp - pcam.pos; float dz = dot(v, pcam.d); if (dz > .01f) {
        float sc = pcam.f / dz; float u = W * .5f - .5f + sc * dot(v, pcam.r), t = Hh * .5f - .5f - sc * dot(v, pcam.u); int k = (int)floorf(u), l = (int)floorf(t);
        if (k >= 0 && l >= 0 && k < W - 1 && l < Hh - 1) {
          Px* q = &hist[l * W + k]; float fx = u - k, fy = t - l; V hc = mix(mix(q[0].c, q[1].c, fx), mix(q[W].c, q[W + 1].c, fx), fy);
          float hz = fabsf(q[(fx > .5f) + (fy > .5f) * W].z); float agree = sm(zz * .04f + .02f, zz * .004f + .002f, fabsf(hz - len(v)));
          float w = (z < 0 ? .55f : .8f) * agree;
          // 限制历史颜色偏离，减少拖影
          c = mix(c, hc, w);
        }
      }
    }
    cur[i] = {c, z};
  }
  haveHist = true;
}
void post(int f) {
  // 景深（按焦距、光圈、对焦距离算弥散圆）
  float fl = cam.focal * .001f, N = max(1.f, cam.fstop), Sd = max(.05f, cam.focus);
  float kcoc = (fl * fl / (N * (Sd - fl))) / (cam.sensor * .001f) * W; // 像素
  vector<V> A(W * Hh);
  #pragma omp parallel for schedule(dynamic, 4)
  for (int y = 0; y < Hh; y++) for (int x = 0; x < W; x++) {
    int i = y * W + x; float z = fabsf(cur[i].z); float coc = min(W * .02f, kcoc * fabsf(1 - Sd / max(.01f, z)));
    V c = cur[i].c;
    if (cam.fstop < 30 && coc > .7f) {
      V sum = c; float ws = 1; int n = coc > 6 ? 36 : 18;
      for (int k = 0; k < n; k++) { float a = k * 2.39996f, rr = coc * sqrtf((k + .5f) / n); int xx = x + (int)lrintf(rr * cosf(a)), yy = y + (int)lrintf(rr * sinf(a)); if (xx < 0 || yy < 0 || xx >= W || yy >= Hh) continue;
        Px& q = cur[yy * W + xx]; float zq = fabsf(q.z); float cq = min(W * .02f, kcoc * fabsf(1 - Sd / max(.01f, zq)));
        float w = (zq < z - .02f) ? sat(cq / max(rr, .5f)) : 1.f; // 前景只在自身弥散圆够大时覆盖
        sum += q.c * w; ws += w; }
      c = sum / ws;
    }
    A[i] = c * powf(2.f, env[19]);
  }
  // 泛光：亮部 1/4 分辨率模糊
  int w4 = W / 4, h4 = Hh / 4; vector<V> B(w4 * h4, ZERO), B2(w4 * h4);
  for (int y = 0; y < h4; y++) for (int x = 0; x < w4; x++) { V s = ZERO; for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) s += A[(y * 4 + a) * W + x * 4 + b]; s = s / 16.f; float l = lum(s); B[y * w4 + x] = s * (sm(.8f, 4.f, l)); }
  for (int it = 0; it < 3; it++) {
    int rr = 2 << it;
    #pragma omp parallel for
    for (int y = 0; y < h4; y++) for (int x = 0; x < w4; x++) { V s = ZERO; float ws = 0; for (int k = -rr; k <= rr; k++) { int xx = min(max(x + k, 0), w4 - 1); float wk = expf(-k * k / (.5f * rr * rr)); s += B[y * w4 + xx] * wk; ws += wk; } B2[y * w4 + x] = s / ws; }
    #pragma omp parallel for
    for (int y = 0; y < h4; y++) for (int x = 0; x < w4; x++) { V s = ZERO; float ws = 0; for (int k = -rr; k <= rr; k++) { int yy = min(max(y + k, 0), h4 - 1); float wk = expf(-k * k / (.5f * rr * rr)); s += B2[yy * w4 + x] * wk; ws += wk; } B[y * w4 + x] = s / ws; }
  }
  float bloom = env[15];
  #pragma omp parallel for schedule(static)
  for (int y = 0; y < Hh; y++) for (int x = 0; x < W; x++) {
    int i = y * W + x; float bx = (x + .5f) / 4 - .5f, by = (y + .5f) / 4 - .5f; int k = min(max((int)bx, 0), w4 - 2), l = min(max((int)by, 0), h4 - 2); float fx = sat(bx - k), fy = sat(by - l);
    V bl = mix(mix(B[l * w4 + k], B[l * w4 + k + 1], fx), mix(B[(l + 1) * w4 + k], B[(l + 1) * w4 + k + 1], fx), fy);
    V c = A[i] + bl * bloom;
    float vig = 1 - .35f * (sq((x - W * .5f) / W) + sq((y - Hh * .5f) / W)) * 2.2f; c = c * vig;
    // 胶片曲线（ACES 近似）+ 轻微的冷暗部、暖高光
    auto tm = [](float v) { v = max(0.f, v); return sat((v * (2.51f * v + .03f)) / (v * (2.43f * v + .59f) + .14f)); };
    V t = {tm(c.x), tm(c.y), tm(c.z)}; float L = lum(t);
    t = t + V{-.012f, .004f, .02f} * (1 - L) * (1 - L) * .6f + V{.01f, .004f, -.008f} * L;
    auto g = [](float v) { v = sat(v); return v <= .0031308f ? v * 12.92f : 1.055f * powf(v, 1 / 2.4f) - .055f; };
    float gr = (rnd(i * 3 + f * 7919) - .5f) * .018f;
    V o = {g(t.x) + gr, g(t.y) + gr, g(t.z) + gr};
    rgb[3 * i] = (uint8_t)(sat(o.x) * 255 + .5f); rgb[3 * i + 1] = (uint8_t)(sat(o.y) * 255 + .5f); rgb[3 * i + 2] = (uint8_t)(sat(o.z) * 255 + .5f);
  }
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: yeyu scene.bin W still OUT frames... | range LO HI\n"); return 1; }
  t0 = omp_get_wtime(); dev = rtcNewDevice(nullptr);
  load(argv[1]); W = atoi(argv[2]); Hh = W * 9 / 16; if (getenv("YY_ASPECT")) Hh = (int)(W / atof(getenv("YY_ASPECT")));
  logt("load");
  M34 I{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}}; (void)I;
  for (auto& s : stats) push(S, meshes[s.m], s.M);
  commit(S, false); logt("static BVH");
  fprintf(stderr, "static: %zu verts %zu tris\n", S.p.size(), S.f.size() / 3);
  // 烘焙缓存以几何规模和光源命名
  { uint32_t h = S.p.size() * 2654435761u; for (size_t i = 0; i < S.p.size(); i += 97) h = hash1(h ^ (uint32_t)(S.p[i].x * 1000) ^ ((uint32_t)(S.p[i].y * 1000) << 8)); for (auto& lt : ltracks) for (int k = 0; k < 15; k++) h = hash1(h ^ (uint32_t)(lt.P[0][k] * 1000)); bakeName = string(argv[1]) + ".bake" + to_string(h); }
  int q = getenv("YY_QUALITY") ? atoi(getenv("YY_QUALITY")) : 1;
  bake(q); bakeRainFloor();
  cur.resize(W * Hh); hist.resize(W * Hh); rgb.resize(W * Hh * 3);
  string mode = argv[3];
  if (mode == "still") {
    string out = argv[4]; int spp = getenv("YY_SPP") ? atoi(getenv("YY_SPP")) : 1;
    for (int a = 5; a < argc; a++) {
      int f = atoi(argv[a]); double st = omp_get_wtime(); haveHist = false;
      for (int p = 0; p < spp; p++) { renderFrame(f, p, p == 0 && spp == 1); hist.swap(cur); }
      hist.swap(cur); post(f);
      char nm[512]; snprintf(nm, sizeof nm, "%s/f%04d.ppm", out.c_str(), f); FILE* o = fopen(nm, "wb"); fprintf(o, "P6\n%d %d\n255\n", W, Hh); fwrite(rgb.data(), 1, rgb.size(), o); fclose(o);
      fprintf(stderr, "frame %d  %.2f s (spp %d)\n", f, omp_get_wtime() - st, spp);
    }
  } else {
    int lo = atoi(argv[4]), hi = atoi(argv[5]);
    // 预热：从镜头起点前若干帧开始累积，保证第一帧也有历史
    int warm = getenv("YY_WARM") ? atoi(getenv("YY_WARM")) : 3;
    int start = lo; for (int k = 0; k < warm && start > 0; k++) { setFrame(start - 1); if ((int)camT[start - 1][13] != (int)camT[lo][13]) break; start--; }
    for (int f = start; f < hi; f++) {
      double st = omp_get_wtime(); renderFrame(f, 0, false); post(f); hist.swap(cur);
      if (f >= lo) { fwrite(rgb.data(), 1, rgb.size(), stdout); fflush(stdout); }
      if (f % 24 == 0 || f < lo + 2) fprintf(stderr, "frame %d  %.2f s  total %.1f\n", f, omp_get_wtime() - st, omp_get_wtime() - t0);
    }
  }
  return 0;
}
