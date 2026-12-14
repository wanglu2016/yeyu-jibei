// 夜雨寄北 | 向量与随机数
#pragma once
#include <cmath>
#include <cstdint>
#include <algorithm>
using std::min; using std::max;
struct V { float x, y, z; };
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator-(V a) { return {-a.x, -a.y, -a.z}; }
inline V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline V operator*(V a, float b) { return {a.x * b, a.y * b, a.z * b}; }
inline V operator*(float b, V a) { return {a.x * b, a.y * b, a.z * b}; }
inline V operator/(V a, float b) { return a * (1.f / b); }
inline V& operator+=(V& a, V b) { a = a + b; return a; }
inline V& operator*=(V& a, float b) { a = a * b; return a; }
inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len(V a) { return sqrtf(dot(a, a)); }
inline V unit(V a) { return a * (1.f / sqrtf(1e-20f + dot(a, a))); }
inline float sat(float a) { return a < 0 ? 0 : a > 1 ? 1 : a; }
inline V satv(V a) { return {sat(a.x), sat(a.y), sat(a.z)}; }
inline float sm(float a, float b, float x) { float t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }
inline float sq(float x) { return x * x; }
inline V mix(V a, V b, float t) { return a + (b - a) * t; }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline float lum(V a) { return a.x * .2126f + a.y * .7152f + a.z * .0722f; }
inline V vmax(V a, float b) { return {max(a.x, b), max(a.y, b), max(a.z, b)}; }
inline V expv(V a) { return {expf(a.x), expf(a.y), expf(a.z)}; }
constexpr V UP = {0, 0, 1}, ONE = {1, 1, 1}, ZERO = {0, 0, 0};
inline uint32_t hash1(uint32_t v) { v ^= v >> 16; v *= 0x7feb352d; v ^= v >> 15; v *= 0x846ca68b; v ^= v >> 16; return v; }
inline float rnd(uint32_t i) { return (hash1(i) & 0xffffff) * 5.96046448e-8f; }
inline uint32_t hash3(int a, int b, int c) { return hash1(uint32_t(a) * 73856093u ^ hash1(uint32_t(b) * 19349663u ^ hash1(uint32_t(c) * 83492791u))); }
struct Rng { uint32_t s; float next() { s = s * 747796405u + 2891336453u; uint32_t w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u; return ((w >> 22) ^ w) * 2.3283064e-10f; } };
inline void basis(V n, V& t, V& b) { t = unit(cross(fabsf(n.x) < .8f ? V{1, 0, 0} : V{0, 1, 0}, n)); b = cross(n, t); }
inline V cosdir(V n, float u1, float u2) { V t, b; basis(n, t, b); float r = sqrtf(u1), a = 6.2831853f * u2; return unit(t * (r * cosf(a)) + b * (r * sinf(a)) + n * sqrtf(max(0.f, 1 - u1))); }
inline V reflect(V d, V n) { return d - n * (2 * dot(d, n)); }
// 值噪声（用于火焰摇曳、水纹、雨的风）
inline float vnoise3(float x, float y, float z, int seed) {
  int i = (int)floorf(x), j = (int)floorf(y), k = (int)floorf(z); float u = x - i, v = y - j, w = z - k;
  u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v); w = w * w * (3 - 2 * w);
  auto h = [&](int a, int b, int c) { return (hash3(a + seed * 131, b, c) & 0xffff) / 32767.5f - 1; };
  return mix(mix(mix(h(i, j, k), h(i + 1, j, k), u), mix(h(i, j + 1, k), h(i + 1, j + 1, k), u), v),
             mix(mix(h(i, j, k + 1), h(i + 1, j, k + 1), u), mix(h(i, j + 1, k + 1), h(i + 1, j + 1, k + 1), u), v), w);
}
inline float fbm3(float x, float y, float z, int seed, int oct = 4) { float s = 0, a = .5f; for (int o = 0; o < oct; o++) { s += a * vnoise3(x, y, z, seed + o); x = x * 2.03f + 17.1f; y = y * 2.01f - 3.3f; z = z * 1.97f + 7.7f; a *= .5f; } return s; }
