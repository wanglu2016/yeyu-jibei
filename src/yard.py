# 夜雨寄北 | 巴山院落与远山：地面、秋池（池岸、驳岸石、下水石阶）、石板路、院墙、山、山上的树、远处人家的灯。
# 屋在原点，正面朝 -Y。池中心在屋前偏左。水位随时间上涨（见 film.py 的 water_level）。
import numpy as np
from meshkit import Kit
from sdf import mesh, ellipsoid, displace, fbm, A
from person import cached

POND_C = np.array([-1.1, -6.7]); POND_AX = (2.6, 1.9)
STEP_TH = 1.35  # 石阶所在的方位角（朝屋）
WATER0, WATER1 = -.33, -.19   # 夜里涨了 14 厘米：没过一级石阶

def pond_r(th):
    return 1 + .1 * np.sin(2 * th + 1) + .07 * np.sin(3 * th + 2.3) + .04 * np.sin(5 * th + .7)

def pond_inside(x, y):
    dx = (x - POND_C[0]) / POND_AX[0]; dy = (y - POND_C[1]) / POND_AX[1]; r = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    return r / pond_r(th)   # <1 在池内

def ground_z(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    z = .02 * np.sin(x * .7 + 1) * np.sin(y * .5) + .012 * np.sin(x * 2.3 + y * 1.7)
    q = pond_inside(x, y)
    basin = -.8 * np.clip((1.08 - q) / .25, 0, 1) ** 1.3
    z = z + basin
    # 院外向南下坡
    z = z - np.clip((-12.6 - y) / 1, 0, 1) * 0
    return z

def courtyard(k, rng):
    # 地面网格（含池底）
    def fn(u, v):
        x = -9 + u * 18; y = -13 + v * 15.5; return np.stack([x, y, ground_z(x, y)], -1)
    def colf(P):
        x, y, z = P.T; q = pond_inside(x, y)
        earth = np.array([92, 74, 56.]); moss = np.array([66, 82, 48.]); mud = np.array([52, 44, 36.])
        n = fbm(P * [1, 1, 0], .7, 3, 4); n2 = fbm(P * [1, 1, 0], .15, 2, 8)
        mossw = np.clip(1 - np.abs(q - 1.08) / .12, 0, 1) * .8 + np.clip(n * 2 - .2, 0, 1) * .4
        c = np.outer(1 + .15 * n2, earth)
        c = c * (1 - mossw[:, None]) + moss * mossw[:, None]
        c = np.where((q < 1.0)[:, None], mud * (1 + .1 * n2[:, None]), c)
        return c
    k.grid(fn, 300, 260, colf, 'earth', name='地')
    # 驳岸石：沿池岸两圈
    rocks = []
    for ring, (rr, zoff, sz) in enumerate(((1.0, -.12, .32), (1.08, .02, .26))):
        n = int(2 * np.pi * np.mean(POND_AX) / (sz * 1.25))
        for i in range(n):
            th = 2 * np.pi * (i + rng.uniform(-.2, .2)) / n
            if abs(np.angle(np.exp(1j * (th - STEP_TH)))) < .3: continue
            r = pond_r(th) * rr; x = POND_C[0] + POND_AX[0] * r * np.cos(th); y = POND_C[1] + POND_AX[1] * r * np.sin(th)
            s = sz * rng.uniform(.7, 1.3); rocks.append((x, y, zoff + rng.uniform(-.05, .05), s, rng.integers(1 << 20)))
    for (x, y, z, s, seed) in rocks:
        v, f, n = cached(('rock', round(s, 2), int(seed) % 12), lambda s=s, seed=seed: _rock(s, seed))
        R = _rz(seed * .37); P = v @ R.T + [x, y, z]
        c = np.outer(1 + .1 * fbm(P, .2, 2, 3), [104, 100, 92]) * (1 - .25 * np.clip((P[:, 2] - z) / s, -1, 0)[:, None] ** 2)
        moss = np.clip((P[:, 2] - z) / s - .3, 0, 1) * np.clip(fbm(P, .15, 2, 9) + .2, 0, 1)
        c = c * (1 - moss[:, None]) + np.array([60, 80, 44.]) * moss[:, None]
        k.add('stone', P, f, (n @ R.T), c, 0, '驳岸石')
    # 下水石阶：四级
    th = STEP_TH; r0 = pond_r(th); dirv = np.array([np.cos(th) * POND_AX[0], np.sin(th) * POND_AX[1]]); dirv /= np.linalg.norm(dirv)
    top = POND_C + np.array([POND_AX[0] * np.cos(th), POND_AX[1] * np.sin(th)]) * r0 * 1.12
    ang = np.arctan2(dirv[1], dirv[0])
    for i in range(4):
        c = top - dirv * (.32 * i + .1); z = -.14 * i - .02
        k.box((c[0], c[1], z - .09), (.2, .6, .09), _rz(ang), col=np.array([128, 124, 116.]) * (1 - .06 * i), kind='stone', rng=rng, jitter=.05, name='石阶')
    steps = dict(top=top, dir=dirv, ang=ang)
    # 石板路：屋前踏道到池边石阶
    a = np.array([0, -3.35]); b = top + dirv * .5
    L = np.linalg.norm(b - a); d = (b - a) / L; nst = int(L / .55)
    for i in range(nst):
        c = a + d * (i + .5) * L / nst + rng.normal(0, .04, 2)
        k.box((c[0], c[1], ground_z(c[0], c[1]) + .01), (.36 + rng.uniform(-.05, .05), .24 + rng.uniform(-.04, .04), .035), _rz(np.arctan2(d[1], d[0]) + np.pi / 2 + rng.normal(0, .08)),
              col=(118, 114, 106), kind='stone', rng=rng, jitter=.08, name='石板路')
    # 院墙：白灰墙身、瓦顶
    for (x0, y0, x1, y1) in ((-8.6, -12.6, 8.6, -12.6), (-8.6, -12.6, -8.6, 1.5), (8.6, -12.6, 8.6, 1.5)):
        a = np.array([x0, y0]); b = np.array([x1, y1]); L = np.linalg.norm(b - a); d = (b - a) / L; ang = np.arctan2(d[1], d[0])
        nseg = int(L / 2.0)
        for i in range(nseg):
            c = a + d * (i + .5) * L / nseg
            k.box((c[0], c[1], 1.0), (L / nseg / 2, .17, 1.0), _rz(ang), col=np.array([192, 184, 166.]) * rng.uniform(.9, 1.0), kind='plaster', name='墙')
            k.box((c[0], c[1], 2.08), (L / nseg / 2 + .02, .3, .07), _rz(ang), col=(70, 72, 74), kind='tile', name='墙')
            k.box((c[0], c[1], 2.2), (L / nseg / 2 + .02, .12, .07), _rz(ang), col=(64, 66, 68), kind='tile', name='墙')
    return steps

def _rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def _rock(s, seed):
    f = ellipsoid((0, 0, 0), (s * .6, s * .45, s * .35))
    f = displace(f, lambda P: fbm(P + seed, s * .5, 3, int(seed) % 97) * s * .18 + fbm(P, s * .12, 2, 5) * s * .03)
    return mesh(f, (-s, -s, -s * .7), (s, s, s * .7), max(.012, s / 22))

def water_mesh(n=90):
    """池面：池岸轮廓以内的圆盘网格（局部 z=0，按帧平移到水位）。"""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); P = [np.array([POND_C[0], POND_C[1], 0])]; F = []
    rings = 14
    for j in range(1, rings + 1):
        rr = j / rings * 1.06
        for i in range(n):
            P.append([POND_C[0] + POND_AX[0] * pond_r(th[i]) * rr * np.cos(th[i]), POND_C[1] + POND_AX[1] * pond_r(th[i]) * rr * np.sin(th[i]), 0])
    for i in range(n): F.append((0, 1 + i, 1 + (i + 1) % n))
    for j in range(rings - 1):
        for i in range(n):
            a = 1 + j * n + i; b = 1 + j * n + (i + 1) % n; F += [(a, a + n, b), (b, a + n, b + n)]
    P = np.array(P); return P, np.array(F), np.tile([0, 0, 1.], (len(P), 1))

def icosphere(sub):
    t = (1 + 5 ** .5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        mid = {}; F2 = []
        def m(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid: v = V[a] + V[b]; V.append(v / np.linalg.norm(v)); mid[key] = len(V) - 1
            return mid[key]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a); F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = F2
    return np.array(V), np.array(F)

def mountains(k, rng):
    """远山：近处 600 米见方、5 米网格；远处 9 公里见方、45 米网格。屋在一处山腰台地上。"""
    def H(x, y):
        P3 = np.stack([x, y, np.zeros_like(x)], -1)
        n1 = fbm(P3, 700, 5, 21); ridge = np.clip(1 - np.abs(fbm(P3, 420, 4, 33)) * 2.2, 0, 1) ** 2
        r = np.hypot(x, y * 1.2)
        # 屋后（北）是上坡，屋前（南）下到谷底，谷对面又起山
        back = np.where(y > 0, .5 * y + 140 * np.clip(y / 700, 0, 1) ** 1.5 * 3, 0)
        front = np.where(y < -14, -.45 * (-14 - y), 0)
        valley = np.where(y < -14, np.maximum(front, -160) + 520 * np.clip((-y - 420) / 1400, 0, 1) ** 1.2, 0)
        corridor = np.clip(1 - np.abs(x) / 160, 0, 1) * np.clip((-y - 14) / 30, 0, 1) * np.clip((420 + y) / 60, 0, 1)
        h = back + valley + 90 * n1 * (1 - .8 * corridor) + 160 * ridge * np.clip(r / 400, 0, 1) * (1 - corridor)
        terrace = np.clip((r - 22) / 40, 0, 1) ** 2
        h = h * terrace + (1 - terrace) * (-.25)
        # 他日的西窗在 x=+400：那里是北方城中的平地
        rx = np.hypot(x - 400, y); town = np.clip((rx - 70) / 160, 0, 1) ** 2
        return h * town + (1 - town) * (-.35)
    # 以屋为圆心的放射形网格：半径按等比增长（近处 0.6 米一圈，五公里处约 70 米），没有接缝和重叠
    nr, na = 230, 900
    rr = 3.0 * (6000 / 3.0) ** (np.arange(nr) / (nr - 1)); aa = np.linspace(0, 2 * np.pi, na, endpoint=False)
    R_, A_ = np.meshgrid(rr, aa, indexing='ij'); X = (R_ * np.cos(A_)).ravel(); Y = (R_ * np.sin(A_)).ravel(); Z = H(X, Y)
    P = np.stack([X, Y, Z], 1)
    idx = np.arange(nr * na).reshape(nr, na); F = []
    a0 = idx[:-1, :]; a1 = idx[:-1, np.r_[1:na, 0]]; b0 = idx[1:, :]; b1 = idx[1:, np.r_[1:na, 0]]
    F = np.concatenate([np.stack([a0.ravel(), b0.ravel(), a1.ravel()], 1), np.stack([a1.ravel(), b0.ravel(), b1.ravel()], 1)])
    e = .5
    dzx = (H(X + e, Y) - H(X - e, Y)) / (2 * e); dzy = (H(X, Y + e) - H(X, Y - e)) / (2 * e)
    N = np.stack([-dzx, -dzy, np.ones_like(dzx)], 1); N /= np.linalg.norm(N, axis=1, keepdims=True)
    col = np.outer(1 + .2 * fbm(P, 60, 2, 2), [54, 62, 46])
    col = np.where((N[:, 2] < .75)[:, None], col * .8 + np.array([70, 66, 60.]) * .2, col)
    k.add('moss', P, F, N, col, 0, '山')
    # 山上的树：圆锥和团块，作剪影
    trees = []
    for i in range(2600):
        r = 30 + rng.exponential(500); a = rng.uniform(0, 2 * np.pi); x, y = r * np.cos(a), r * np.sin(a)
        if r < 32 and y > -14: continue
        if y < -12 and abs(x) < 70 and r < 230: continue
        if np.hypot(x - 400, y) < 260: continue   # 屋前坡地留空（梯田），远景机位从这里飞进来
        z = H(np.array([x]), np.array([y]))[0]; trees.append((x, y, z, rng.uniform(6, 16) * (1 + r / 1500)))
    # 屋后与两侧坡上加密：近处的树按巴山常见的马尾松、柏木、阔叶杂木三种做成团簇树冠，远处仍用简单锥体
    for i in range(1700):
        r = np.sqrt(rng.uniform(22 ** 2, 260 ** 2)); a = rng.uniform(0, 2 * np.pi); x, y = r * np.cos(a), r * np.sin(a)
        if r < 26 and y > -14: continue
        if y < -12 and abs(x) < 70 and r < 230: continue
        z = H(np.array([x]), np.array([y]))[0]; trees.append((x, y, z, rng.uniform(7, 15)))
    blobs = []   # (中心, 半径xyz, 颜色, 细分)
    for x, y, z, h in trees:
        r = np.hypot(x, y)
        if r > 300:
            if rng.random() < .5:
                k.cyl((x, y, z - 1), (x, y, z + h), h * .28, 7, col=np.array([36, 46, 34.]) * rng.uniform(.7, 1.2), kind='leaf', r2=.01, aux=0, name='山树')
            else:
                k.cyl((x, y, z - 1), (x, y, z + h * .5), .3, 5, col=(50, 40, 32), kind='bark', name='山树')
                for j in range(3):
                    c = np.array([x, y, z + h * (.55 + .15 * j)]) + rng.normal(0, h * .08, 3)
                    k.cyl(c - [0, 0, h * .18], c + [0, 0, h * .18], h * .25, 7, col=np.array([40, 52, 36.]) * rng.uniform(.7, 1.2), kind='leaf', r2=h * .12, aux=0, name='山树')
            continue
        sub = 1 if r < 130 else 0; t = rng.random(); lean = rng.normal(0, .04, 2) * h; tone = rng.uniform(.75, 1.2)
        if t < .4:   # 马尾松：细高的干，顶上几层扁平的针叶团
            top = np.array([x + lean[0], y + lean[1], z + h * .82])
            k.cyl((x, y, z - .8), top, h * .02, 6, col=(58, 44, 34), kind='bark', name='山树', r2=h * .008)
            for j in range(rng.integers(4, 7)):
                f = rng.uniform(.55, 1.0); c = np.array([x, y, z]) + (top - [x, y, z]) * f + np.r_[rng.normal(0, h * .12, 2), h * rng.uniform(.0, .08)]
                w = h * rng.uniform(.13, .22) * (1.15 - .5 * f); blobs.append((c, (w, w * rng.uniform(.8, 1.2), w * .38), np.array([32, 44, 30.]) * tone, sub))
        elif t < .7:   # 柏木：窄塔形
            for j in range(6):
                f = .12 + j * .15; w = h * .13 * (1 - f * .72)
                c = np.array([x + lean[0] * f, y + lean[1] * f, z + h * f]) + rng.normal(0, h * .015, 3)
                blobs.append((c, (w, w, h * .11), np.array([28, 38, 30.]) * tone, sub))
        else:   # 阔叶杂木：圆团
            top = np.array([x + lean[0], y + lean[1], z + h * .55])
            k.cyl((x, y, z - .8), top, h * .028, 6, col=(56, 46, 36), kind='bark', name='山树', r2=h * .014)
            for j in range(rng.integers(5, 9)):
                c = top + np.r_[rng.normal(0, h * .17, 2), h * rng.uniform(.05, .35)]; w = h * rng.uniform(.16, .24)
                blobs.append((c, (w, w, w * .8), np.array([42, 54, 34.]) * tone * rng.uniform(.9, 1.1), sub))
    # 坡上灌丛，打破大坡面的光滑
    for i in range(2600):
        r = np.sqrt(rng.uniform(18 ** 2, 240 ** 2)); a = rng.uniform(0, 2 * np.pi); x, y = r * np.cos(a), r * np.sin(a)
        if r < 22 and y > -14: continue
        if y < -12 and abs(x) < 40 and r < 120: continue
        z = H(np.array([x]), np.array([y]))[0]; w = rng.uniform(.8, 2.4)
        blobs.append((np.array([x, y, z + w * .25]), (w, w * rng.uniform(.7, 1.3), w * .55), np.array([40, 50, 32.]) * rng.uniform(.7, 1.15), 1 if r < 130 else 0))
    for sub in (0, 1):
        V0, F0 = icosphere(sub); P = []; Fs = []; N = []; C = []; off = 0
        for c, rad, col, sb_ in blobs:
            if sb_ != sub: continue
            rad = np.asarray(rad); d = 1 + rng.normal(0, .12, len(V0)); p = c + V0 * rad * d[:, None]
            n = V0 / rad; n /= np.linalg.norm(n, axis=1, keepdims=True)
            shade = (.78 + .3 * (V0[:, 2] * .5 + .5))[:, None]   # 下暗上亮
            P.append(p); N.append(n); C.append(np.clip(col * shade * rng.uniform(.92, 1.08, (len(V0), 1)), 0, 255)); Fs.append(F0 + off); off += len(V0)
        if P: k.add('leaf', np.concatenate(P), np.concatenate(Fs), np.concatenate(N), np.concatenate(C), 0, '山树')
    # 远处人家的灯
    lights = []
    for i in range(14):
        r = rng.uniform(250, 1800); a = rng.uniform(-np.pi * .9, -np.pi * .1); x, y = r * np.cos(a), r * np.sin(a); z = H(np.array([x]), np.array([y]))[0] + 2
        if np.hypot(x - 400, y) < 300: continue
        lights.append((x, y, z)); k.cyl((x, y, z), (x, y, z + .8), .5, 6, col=(255, 170, 90), kind='glow', name='灯')
    return H, lights
