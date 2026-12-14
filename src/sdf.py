# 夜雨寄北 | 有向距离场造型：用光滑并集把椭球、圆锥、圆角盒捏成人头、手、袍，再用 Marching Cubes 取面
# 单位米，Z 向上，人物正面朝 -Y。所有函数都接收 (N,3) 的点并返回 (N,) 距离。
import numpy as np
from skimage.measure import marching_cubes

def A(v): return np.asarray(v, dtype=np.float64)

def rotm(rx=0, ry=0, rz=0):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    X = A([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); Y = A([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Z = A([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Z @ Y @ X

def sphere(c, r):
    c = A(c); return lambda P: np.sqrt(((P - c) ** 2).sum(-1)) - r

def ellipsoid(c, r, R=None):
    c = A(c); r = A(r); Ri = None if R is None else A(R).T
    def f(P):
        q = P - c
        if Ri is not None: q = q @ Ri.T
        k0 = np.sqrt(((q / r) ** 2).sum(-1)); k1 = np.sqrt(((q / (r * r)) ** 2).sum(-1))
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9)
    return f

def cone(a, b, ra, rb=None):
    """圆锥胶囊：a、b 两端半径 ra、rb（iq 的 round cone）。"""
    a = A(a); b = A(b); rb = ra if rb is None else rb
    ba = b - a; l2 = ba @ ba; rr = ra - rb; a2 = l2 - rr * rr; il2 = 1 / l2
    def f(P):
        pa = P - a; y = pa @ ba; z = y - l2
        x2v = pa * l2 - y[:, None] * ba; x2 = (x2v ** 2).sum(-1); y2 = y * y * l2; z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        d = np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - rb,
            np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - ra,
                     (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + y * rr) * il2 - ra))
        return d
    return f

def chain(points, radii):
    """沿一串点的圆锥链（手指、袖、带）。"""
    fs = [cone(points[i], points[i + 1], radii[i], radii[i + 1]) for i in range(len(points) - 1)]
    return union(*fs)

def box(c, half, R=None, rad=0.0):
    c = A(c); h = A(half) - rad; Ri = None if R is None else A(R).T
    def f(P):
        q = P - c
        if Ri is not None: q = q @ Ri.T
        q = np.abs(q) - h
        return np.sqrt((np.maximum(q, 0) ** 2).sum(-1)) + np.minimum(q.max(-1), 0) - rad
    return f

def cyl(c, r, h, R=None, rad=0.0):
    """竖直圆柱（局部 Z 轴），半高 h。"""
    c = A(c); Ri = None if R is None else A(R).T
    def f(P):
        q = P - c
        if Ri is not None: q = q @ Ri.T
        d = np.stack([np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - r + rad, np.abs(q[:, 2]) - h + rad], -1)
        return np.minimum(d.max(-1), 0) + np.sqrt((np.maximum(d, 0) ** 2).sum(-1)) - rad
    return f

def smin(a, b, k):
    if k <= 0: return np.minimum(a, b)
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)

def smax(a, b, k): return -smin(-a, -b, k)

def union(*fs, k=0.0):
    def f(P):
        d = fs[0](P)
        for g in fs[1:]: d = smin(d, g(P), k)
        return d
    return f

def sub(f, g, k=0.0): return lambda P: smax(f(P), -g(P), k)
def inter(f, g, k=0.0): return lambda P: smax(f(P), g(P), k)
def shell(f, t): return lambda P: np.abs(f(P)) - t
def offset(f, t): return lambda P: f(P) - t
def displace(f, g): return lambda P: f(P) + g(P)

def blend(f, g, k):
    """k 可以是点位置的函数，用来让不同部位融合程度不同。"""
    return lambda P: smin(f(P), g(P), k(P) if callable(k) else k)

# ---- 程序噪声（值噪声 fBm），用于布纹、皱褶、皮肤起伏 ----
def _hash3(i, j, k, s):
    h = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (s * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xffff) / 32767.5 - 1

def vnoise(P, scale, seed=0):
    q = P / scale; i = np.floor(q).astype(np.int64); u = q - i; u = u * u * (3 - 2 * u)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                out = out + w * _hash3(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out

def fbm(P, scale, oct=4, seed=0, gain=.5):
    v = 0; a = 1; s = scale; n = 0
    for o in range(oct):
        v = v + a * vnoise(P, s, seed + o * 17); n += a; a *= gain; s *= .5
    return v / n

# ---- 取面 ----
def _grid_eval(f, xs, chunk=600000):
    n = [len(x) for x in xs]; vol = np.empty(n, dtype=np.float32); step = max(1, chunk // (n[1] * n[2]))
    for i0 in range(0, n[0], step):
        i1 = min(n[0], i0 + step)
        X, Y, Z = np.meshgrid(xs[0][i0:i1], xs[1], xs[2], indexing='ij')
        vol[i0:i1] = f(np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)).reshape(i1 - i0, n[1], n[2])
    return vol

def mesh(f, lo, hi, h, grad_eps=None, band=3.0):
    """在包围盒 [lo,hi] 上以体素 h 取零等值面，返回 (顶点, 三角, 法线)。
    先用 4h 的粗网格求值，只在等值面附近的窄带里精算，其余用粗网格插值（只需符号正确）。
    法线取距离场梯度，比网格法线平滑。"""
    from scipy.ndimage import map_coordinates
    lo = A(lo); hi = A(hi); H = h * 4
    nc = np.ceil((hi - lo) / H).astype(int) + 2
    xc = [lo[i] + np.arange(nc[i]) * H for i in range(3)]
    coarse = _grid_eval(f, xc)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    xs = [lo[i] + np.arange(n[i]) * h for i in range(3)]
    vol = np.empty(n, dtype=np.float32)
    thr = band * H
    for i0 in range(0, n[0], 16):
        i1 = min(n[0], i0 + 16)
        I, J, K = np.meshgrid(np.arange(i0, i1) / 4.0, np.arange(n[1]) / 4.0, np.arange(n[2]) / 4.0, indexing='ij')
        approx = map_coordinates(coarse, [I.ravel(), J.ravel(), K.ravel()], order=1, mode='nearest')
        near = np.abs(approx) < thr
        X, Y, Z = np.meshgrid(xs[0][i0:i1], xs[1], xs[2], indexing='ij')
        P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], -1)
        out = approx.astype(np.float32)
        if near.any(): out[near] = f(P[near])
        vol[i0:i1] = out.reshape(i1 - i0, n[1], n[2])
    v, faces, _, _ = marching_cubes(vol, 0.0, spacing=(h, h, h))
    v = v + lo
    e = grad_eps or h * .5
    g = np.zeros_like(v)
    for k in range(3):
        d = np.zeros(3); d[k] = e
        g[:, k] = f(v + d) - f(v - d)
    nrm = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    faces = faces[:, ::-1].astype(np.int32)
    return v.astype(np.float32), faces, nrm.astype(np.float32)

def relax(v, faces, f, it=2):
    """把顶点沿梯度投回等值面，去掉体素台阶。"""
    for _ in range(it):
        e = 1e-4; g = np.zeros_like(v, dtype=np.float64)
        for k in range(3):
            d = np.zeros(3); d[k] = e; g[:, k] = (f(v + d) - f(v - d)) / (2 * e)
        gn = np.maximum((g ** 2).sum(1), 1e-12)
        v = v - (f(v)[:, None] * g / gn[:, None])
    return v.astype(np.float32)
