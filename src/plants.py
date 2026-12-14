# 夜雨寄北 | 植物：芭蕉（叶沿叶脉撕裂）、竹（节、枝、叶簇）、残荷（折茎、卷曲的枯叶、垂头的莲蓬）、落叶、草丛。
# aux 通道是摆动权重（0–255）：渲染器按它让叶子随风、随雨点抖动。
import numpy as np
from meshkit import Kit

def _leaf_blade(k, base, d, L, Wd, rng, droop=.6, twist=.3, col_up=(70, 110, 46), col_dn=(96, 132, 70), tears=6, kind='leaf', name='', old=0.0, res=(40, 14)):
    """芭蕉叶：长椭圆叶片，中脉拱起后下垂，边缘起伏，沿侧脉随机撕裂成条。d 为叶柄出叶的水平方向。"""
    d = np.asarray(d, float); d = d / np.linalg.norm(d); side = np.cross([0, 0, 1.], d); side /= np.linalg.norm(side)
    nu, nv = res
    tearsU = np.sort(rng.uniform(.12, .95, tears)); tearsS = rng.choice([-1, 1], tears)
    def fn(u, v):
        # u 沿叶长 0→1，v 横向 0→1（0.5 为中脉）
        w = (v - .5) * 2; half = Wd / 2 * np.sin(np.pi * np.clip(u, 0, 1) ** .75) ** .8
        rise = np.sin(u * np.pi * .7) * L * .35 * (1 - droop) - (u ** 2) * L * droop * .55
        along = u * L * (1 - .15 * droop)
        tw = twist * u
        y_ = w * half * np.cos(tw); z_ = w * half * np.sin(tw) + rise - np.abs(w) * half * .18 + .015 * np.sin(u * 60 + v * 5) * np.abs(w) * (1 + old)
        return base + np.outer(along, d) + np.outer(y_, side) + np.outer(z_, [0, 0, 1])
    # 叶片按撕裂线分成若干裂片，各自成网格：裂口沿侧脉方向，边缘干净
    def piece(a_, b_, sgn, ns, nw):
        g = .004
        S_, Wv = np.meshgrid(np.linspace(0, 1, ns), np.linspace(.02, 1, nw), indexing='ij'); S_ = S_.ravel(); Wv = Wv.ravel()
        ua = a_ + g + Wv * .25 * (a_ > 0); ub = b_ - g + Wv * .25 * (b_ < 1)
        uu = np.clip(ua + S_ * (ub - ua), 0, 1); vv = .5 + sgn * .5 * Wv
        P = fn(uu, vv); e = 1e-4
        du = fn(np.clip(uu + e, 0, 1), vv) - fn(np.clip(uu - e, 0, 1), vv); dv = fn(uu, np.clip(vv + e, 0, 1)) - fn(uu, np.clip(vv - e, 0, 1))
        N = np.cross(du, dv) * sgn; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        A_ = (np.arange(ns - 1)[:, None] * nw + np.arange(nw - 1)[None, :]).ravel()
        F = np.concatenate([np.stack([A_, A_ + nw, A_ + 1], 1), np.stack([A_ + 1, A_ + nw, A_ + nw + 1], 1)])
        if sgn < 0: F = F[:, ::-1]
        mid = np.exp(-(Wv / .06) ** 2)
        c = np.outer(np.ones(len(P)), col_up) * (1 + .12 * mid[:, None]) * (1 + .05 * np.sin(Wv * 70 + uu * 4)[:, None])
        if old > 0:
            brown = np.clip((Wv - (1 - old)) / .3, 0, 1) + old * uu * .6
            c = c * (1 - np.clip(brown, 0, 1)[:, None]) + np.array([132, 104, 60.]) * np.clip(brown, 0, 1)[:, None]
        sway = np.clip(uu * 1.1, 0, 1) * 200 + Wv * 55
        k.add(kind, P, F, N, c, sway, name)
    for sgn in (1, -1):
        cuts = [0.0] + sorted(tu for tu, ts in zip(tearsU, tearsS) if ts == sgn) + [1.0]
        for a_, b_ in zip(cuts[:-1], cuts[1:]):
            ns = max(3, int((b_ - a_) * nu * 1.6)); piece(a_, b_, sgn, ns, nv)
    # 中脉（粗一点的脊）
    path = fn(np.linspace(0, 1, nu), np.full(nu, .5))
    k.sweep(path + [0, 0, -.004], lambda j, t: np.array([[-.012 * (1 - t) - .002, 0], [0, -.012 * (1 - t) - .003], [.012 * (1 - t) + .002, 0]]), np.array(col_dn), kind, aux=np.linspace(0, 255, nu).repeat(3), name=name)
    return path

def banana(k, pos, rng, h=1.9, nleaves=9, name='芭蕉'):
    pos = np.asarray(pos, float)
    # 假茎：叶鞘层层包裹，向上略细
    for i in range(3):
        r0 = .11 - i * .02; k.cyl(pos + [0, 0, -.05], pos + [rng.normal(0, .02), rng.normal(0, .02), h - i * .25], r0, 20, col=(88 - i * 6, 104, 58), kind='leaf', r2=r0 * .7, aux=0, name=name)
    for i in range(nleaves):
        a = i * 2.4 + rng.normal(0, .2); d = np.array([np.cos(a), np.sin(a), 0])
        top = h - .1 + rng.uniform(-.25, .1); age = i / nleaves
        old = max(0, (age - .6) * 2) * rng.uniform(.5, 1)
        petiole_end = pos + [0, 0, top] + d * .25 + [0, 0, .25 * (1 - age)]
        k.cyl(pos + [0, 0, top - .25], petiole_end, .018, 8, col=(82, 112, 56), kind='leaf', r2=.012, aux=40, name=name)
        L = rng.uniform(1.2, 1.7); Wd = rng.uniform(.38, .5)
        _leaf_blade(k, petiole_end, d + [0, 0, .4 * (1 - age) - .1], L, Wd, rng, res=(70, 12), droop=.35 + .5 * age + .2 * old, twist=rng.normal(0, .35),
                    col_up=(62 + 10 * rng.normal(), 104 + 8 * rng.normal(), 42), tears=int(4 + 8 * age), name=name, old=old)

def bamboo(k, pos, rng, h=6.5, r=.032, name='竹'):
    pos = np.asarray(pos, float); lean = rng.normal(0, .08, 2)
    nseg = int(h / .32); pts = [pos.copy()]
    for i in range(nseg):
        t = (i + 1) / nseg; pts.append(pos + [lean[0] * t * t * h, lean[1] * t * t * h, t * h])
    col = np.array([92, 116, 62.]) * rng.uniform(.85, 1.1)
    for i in range(nseg):
        a, b = pts[i], pts[i + 1]; rr = r * (1 - .5 * i / nseg)
        sw = min(255, (i / nseg) ** 1.5 * 255)
        k.cyl(a, b, rr, 10, col=col * (1 - .1 * (i / nseg)), kind='bamboo', r2=rr * .985, aux=sw, name=name, caps=False)
        k.cyl(b - [0, 0, .008], b + [0, 0, .008], rr * 1.12, 10, col=col * .8, kind='bamboo', aux=sw, name=name)  # 节
        if i > nseg * .45 and rng.random() < .8:
            for s in (-1, 1):
                if rng.random() < .5: continue
                ang = rng.uniform(0, 2 * np.pi); d = np.array([np.cos(ang), np.sin(ang), .55]); d /= np.linalg.norm(d)
                L = rng.uniform(.35, .8) * (1 - .4 * i / nseg); e = b + d * L
                k.cyl(b, e, .005, 5, col=col * .9, kind='bamboo', r2=.002, aux=min(255, sw + 40), name=name, caps=False)
                for j in range(rng.integers(5, 10)):
                    q = b + d * L * rng.uniform(.4, 1.0); ld = d + rng.normal(0, .6, 3); ld[2] -= .6; ld /= np.linalg.norm(ld)
                    _bamboo_leaf(k, q, ld, rng.uniform(.1, .16), rng, min(255, sw + 80), name)

def _bamboo_leaf(k, base, d, L, rng, sway, name):
    side = np.cross(d, [0, 0, 1.]); n = np.linalg.norm(side); side = side / n if n > 1e-6 else np.array([1, 0, 0.]); up = np.cross(side, d)
    w = L * .11; ts = np.linspace(0, 1, 5); P = []; N = []
    for t in ts:
        ww = w * np.sin(np.pi * min(1, t * 1.15)) ** .7; c = base + d * L * t - up * L * .15 * t * t
        P += [c - side * ww, c, c + side * ww]; N += [up, up, up]
    F = []
    for i in range(len(ts) - 1):
        a = i * 3; F += [(a, a + 3, a + 1), (a + 1, a + 3, a + 4), (a + 1, a + 4, a + 2), (a + 2, a + 4, a + 5)]
    col = np.array([58, 96, 40.]) * rng.uniform(.75, 1.2); col[0] += rng.uniform(0, 30) * (rng.random() < .2)
    k.add('leaf', P, F, N, col, sway, name)

def lotus_dead(k, pos, rng, water_z, name='残荷'):
    """一株残荷：茎从水下出来，可能折断下垂；顶上一片卷曲发褐的枯叶，或一个垂头的莲蓬。"""
    pos = np.asarray(pos, float); h = rng.uniform(.35, 1.1); broken = rng.random() < .45
    base = np.array([pos[0], pos[1], water_z - .4]); mid = base + [rng.normal(0, .05), rng.normal(0, .05), .4 + h * (.55 if broken else 1)]
    k.cyl(base, mid, .007, 7, col=(98, 84, 56), kind='lotus', r2=.0055, aux=60, name=name)
    top = mid
    if broken:
        d = np.array([rng.normal(), rng.normal(), -rng.uniform(.3, 1.2)]); d /= np.linalg.norm(d); top = mid + d * h * .45
        k.cyl(mid, top, .0055, 7, col=(110, 92, 60), kind='lotus', r2=.0045, aux=160, name=name)
    if rng.random() < .35:  # 莲蓬：倒圆锥，顶面有孔
        d = top - (mid if broken else base); d /= np.linalg.norm(d); d = d * .3 + np.array([0, 0, -1]) * .7 if not broken else d
        from props import lathe
        P, F, N = lathe([(0, 0), (.012, .005), (.035, .04), (.045, .055), (.04, .06), (0, .058)], (0, 0, 0), 20)
        z = np.array([0, 0, 1.]); ax = np.cross(z, d); s = np.linalg.norm(ax); c = z @ d
        if s > 1e-6:
            ax /= s; K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); R = np.eye(3) + K * s + K @ K * (1 - c)
        else: R = np.eye(3)
        P = P @ R.T + top; N = N @ R.T
        cc = np.tile([82, 64, 42.], (len(P), 1)); cc[P[:, 2] > top[2] + .04] *= .7
        k.add('lotus', P, F, N, cc, 200, name)
    else:  # 枯叶：圆盘边缘卷起、皱缩，或半没在水里
        R0 = rng.uniform(.13, .28); curl = rng.uniform(.3, 1.0); tilt = rng.normal(0, .5, 2); floating = rng.random() < .3
        cz = water_z + .003 if floating else top[2]; cxy = top[:2] if not floating else pos[:2] + rng.normal(0, .2, 2)
        def fn(u, v):
            r = u * R0 * (1 - .25 * curl * u); a = v * 2 * np.pi
            x = r * np.cos(a); y = r * np.sin(a)
            z = .25 * curl * (u * R0) ** 1.6 * 4 + .02 * np.sin(a * 7 + u * 9) * u + .03 * np.sin(a * 3) * u * curl - .05 * u * u * (1 - curl)
            z = z * (0.3 if floating else 1)
            return np.stack([cxy[0] + x + tilt[0] * z, cxy[1] + y + tilt[1] * z, cz + z + x * tilt[0] * .3], -1)
        cc = lambda P: np.outer(1 + .2 * np.sin(P[:, 0] * 60) * np.sin(P[:, 1] * 50), [104, 84, 52]) * (1 - .2 * rng.random())
        k.grid(fn, 10, 36, cc, 'lotus', aux=lambda P: np.full(len(P), 30 if floating else 220), name=name)

def fallen_leaves(k, center, radius, n, rng, zf, name='落叶'):
    for i in range(n):
        p = np.r_[np.array(center, float)[:2] + rng.normal(0, radius, 2), 0]; z = float(zf(p[0], p[1])) + .004
        a = rng.uniform(0, 2 * np.pi); L = rng.uniform(.05, .11); w = L * rng.uniform(.4, .7)
        d = np.array([np.cos(a), np.sin(a), 0]); s = np.array([-d[1], d[0], 0])
        P = [p + [0, 0, z] - d * L / 2, p + [0, 0, z] + s * w / 2, p + [0, 0, z + .006] + d * L / 2, p + [0, 0, z] - s * w / 2, p + [0, 0, z + .004]]
        F = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]; N = [(0, 0, 1)] * 5
        col = np.array([[150, 96, 40], [170, 130, 52], [120, 70, 36], [96, 88, 48]][rng.integers(4)], float) * rng.uniform(.6, 1.0)
        k.add('leaf', P, F, N, col, 0, name)

def grass(k, center, radius, n, rng, zf, name='草', col=(70, 92, 48), hmax=.25):
    for i in range(n):
        p = np.array(center, float)[:2] + rng.normal(0, radius, 2); z = float(zf(p[0], p[1]))
        for j in range(rng.integers(4, 9)):
            a = rng.uniform(0, 2 * np.pi); h = rng.uniform(.06, hmax); bend = rng.uniform(.2, .8)
            d = np.array([np.cos(a) * bend, np.sin(a) * bend, 1]); s = np.array([-np.sin(a), np.cos(a), 0]) * .004
            b0 = np.array([p[0], p[1], z]); m = b0 + d * h * .5 + [0, 0, 0]; t = b0 + d * h + [d[0] * h * .4, d[1] * h * .4, -h * .25 * bend]
            P = [b0 - s, b0 + s, m - s * .6, m + s * .6, t]; F = [(0, 1, 2), (1, 3, 2), (2, 3, 4)]
            nn = np.cross(s, d); nn /= np.linalg.norm(nn); N = [nn] * 5
            k.add('leaf', P, F, N, np.array(col) * rng.uniform(.7, 1.15), [0, 0, 120, 120, 255], name)
