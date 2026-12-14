# 夜雨寄北 | 组装一个跪坐的人：取面（带缓存）、上色、骨架、权重。
import numpy as np, os, hashlib, pickle
from sdf import mesh, rotm, A, ellipsoid, sub, union, inter, displace, fbm, smin
import figure as fg
from rig import Rig, weights, fixed, blend2

CACHE = os.environ.get('YY_CACHE', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'build', 'cache'))

def cached(key, fn):
    os.makedirs(CACHE, exist_ok=True); h = hashlib.sha1(repr(key).encode()).hexdigest()[:16]; path = os.path.join(CACHE, h + '.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f: return pickle.load(f)
    r = fn()
    with open(path, 'wb') as f: pickle.dump(r, f)
    return r

def uvsphere(c, r, nu=40, nv=28):
    th = np.linspace(0, np.pi, nv); ph = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    T, Ph = np.meshgrid(th, ph, indexing='ij'); d = np.stack([np.sin(T) * np.cos(Ph), np.sin(T) * np.sin(Ph), np.cos(T)], -1).reshape(-1, 3)
    i = np.arange(nv - 1)[:, None] * nu; j = np.arange(nu)[None, :]; a = (i + j).ravel(); b = (i + (j + 1) % nu).ravel()
    F = np.concatenate([np.stack([a, a + nu, b], 1), np.stack([b, a + nu, b + nu], 1)])
    return (np.asarray(c) + d * r).astype('f4'), F.astype('i4'), d.astype('f4')

VERSION = 18

class Person:
    """params: name, skin, robe(颜色), lining, belt, futou, scale, face(脸型参数), seed"""
    def __init__(self, params, quality=1):
        self.P = params; s = params.get('scale', 1.0); self.L = fg.landmarks(s); self.parts = []; self.q = quality
        self.headoff = self.L['head']
        self.build_rig(); self.build()

    # ------------------------------------------------ 骨架
    def build_rig(self):
        L = self.L; r = Rig(); ho = self.headoff
        P = self.P
        self.mh = cached(('mh', VERSION, P.get('age', 40), P.get('slim', .45), P.get('sex', 'male')), lambda: __import__('mh').build({'age': P.get('age', 40), 'slim': P.get('slim', .45), 'sex': P.get('sex', 'male')}))
        eyeT = np.array([0, ho[1] - .0745, ho[2] + .1165]); self.mhT = eyeT - np.array([0, self.mh['eye.L'][0][1], self.mh['eye.L'][0][2]])
        J = {k: v + self.mhT for k, v in self.mh['J'].items()}
        r.add('root', None, L['pelvis'] + [0, 0, -.02], L['lumbar'])
        r.add('spine', 'root', L['lumbar'], L['chest'])
        r.add('chest', 'spine', L['chest'], L['neck'])
        r.add('neck', 'chest', J['neck01____head'], J['head____head'])
        r.add('head', 'neck', J['head____head'], J['head____head'] + [0, 0, .2])
        r.add('jaw', 'head', J['jaw____head'], J['jaw____tail'])
        self.eyes = [self.mh['eye.L'][0] + self.mhT, self.mh['eye.R'][0] + self.mhT]
        for nm, e in zip(('L', 'R'), self.eyes):
            e = np.asarray(e)
            r.add('eye.' + nm, 'head', e, e + [0, -.02, 0]); r.add('lid.' + nm, 'head', e, e + [0, -.018, .004])
        for nm, sx in (('L', 1), ('R', -1)):
            k = ho + [sx * .014, .108, .135]
            r.add('tail1.' + nm, 'head', k, k + [sx * .01, .03, -.12]); r.add('tail2.' + nm, 'tail1.' + nm, k + [sx * .01, .03, -.12], k + [sx * .016, .045, -.27])
        for nm, sx in (('L', 1), ('R', -1)):
            sh, el, wr = L['sh' + nm], L['el' + nm], L['wr' + nm]
            r.add('clav.' + nm, 'chest', L['neck'] + [sx * .02, 0, -.02], sh)
            r.add('upper.' + nm, 'clav.' + nm, sh, el)
            r.add('fore.' + nm, 'upper.' + nm, el, wr)
            r.add('sleeve.' + nm, 'fore.' + nm, (el + wr) * .5 + [0, 0, -.02], (el + wr) * .5 + [0, .0, -.12])
            Hm = self.hand_frame(nm); self.Hm = getattr(self, 'Hm', {}); self.Hm[nm] = Hm
            r.add('hand.' + nm, 'fore.' + nm, wr, Hm[:3, :3] @ [.1, 0, 0] + wr)
        self.rig = r

    def hand_frame(self, nm):
        L = self.L; el, wr = L['el' + nm], L['wr' + nm]; X = wr - el; X = X / np.linalg.norm(X)
        X = X + np.array([0, 0, -.25]); X /= np.linalg.norm(X)
        Z = np.array([0, 0, 1.]) - X * X[2]; Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
        M = np.eye(4); M[:3, 0] = X; M[:3, 1] = Y; M[:3, 2] = Z; M[:3, 3] = wr
        return M

    # ------------------------------------------------ 取面
    def build(self):
        P = self.P; q = self.q; L = self.L; ho = self.headoff; rig = self.rig; rng = np.random.default_rng(P.get('seed', 1))
        face = P.get('face', {})
        hf, E = fg.head_sdf(face)
        self.mh = cached(('mh', VERSION, P.get('age', 40), P.get('slim', .45), P.get('sex', 'male')), lambda: __import__('mh').build({'age': P.get('age', 40), 'slim': P.get('slim', .45), 'sex': P.get('sex', 'male')}))
        mhd = self.mh; T = self.mhT
        v, f, n, W = mhd['head']; V = v + T
        col = self.mh_skin(V, W)
        x, y, z = (V - ho).T
        aux = np.zeros(len(V)); ear = (np.abs(x) > .06) & (y > -.02); aux[ear] = 200
        self.add('脸', V, f, n, col, 'skin', aux, self.w_mhhead(V, W))
        for nm, kd, cc in (('helper-upper-teeth', 'glaze', (214, 204, 180)), ('helper-lower-teeth', 'glaze', (210, 200, 176)), ('helper-tongue', 'skin', (150, 70, 66))):
            tv, tf, tn, _ = mhd[nm]; tv = tv + T
            self.add(nm, tv, tf, tn, cc, kd, 0, fixed(tv, rig, 'jaw' if nm != 'helper-upper-teeth' else 'head'))
        for i, nm in enumerate(('L', 'R')):
            c, r = mhd['eye.' + nm]; c = c + T; p, F_, d = uvsphere(c, r * .93, 48, 32); ang = np.degrees(np.arccos(np.clip(-d[:, 1], -1, 1)))
            cc = np.tile([222, 214, 204], (len(p), 1)).astype(float)
            phi = np.arctan2(d[:, 2], d[:, 0]); rays = .85 + .3 * np.sin(phi * 37) * np.sin(phi * 11 + 1)
            ir = np.array(P.get('iris', (98, 64, 40)), float)
            iris = ang < 23; cc[iris] = np.outer(rays[iris], ir) * (1 - .35 * np.clip((ang[iris] - 8) / 15, 0, 1))[:, None] * 1.0
            limb = (ang > 19) & (ang < 23.5); cc[limb] *= .5
            cc[ang < 8.5] = [6, 5, 5]
            side = (ang > 40) & (ang < 85); cc[side] = cc[side] * np.array([1, .93, .91])
            self.add('眼.' + nm, p, F_, d, cc, 'eye', 0, fixed(p, rig, 'eye.' + nm))
            lp, lq = mhd['lash.' + nm]; lp = lp + T; tri = []
            for q_ in lq: tri += [(q_[0], q_[1], q_[2])] + ([(q_[0], q_[2], q_[3])] if len(q_) == 4 else [])
            tri = np.array(tri); ln = np.tile([0, -1, 0.], (len(lp), 1))
            self.add('睫.' + nm, lp + (lp - c) * .0, tri, ln, (52, 40, 34), 'hair', 0, fixed(lp, rig, 'lid.' + nm)) if P.get('lashes', False) else None
        E = [mhd['eye.L'][0] + T - ho, mhd['eye.R'][0] + T - ho]
        # 幞头
        if P.get('futou', True):
            hv_, hf_, hn_, _ = self.mh['head']; HV = hv_ + self.mhT - ho; HN = hn_
            from scipy.spatial import cKDTree
            tree = cKDTree(HV)
            def dhead(Pq):
                d, i = tree.query(Pq); s_ = np.sign(((Pq - HV[i]) * HN[i]).sum(1)); return d * np.where(s_ == 0, 1, s_)
            yb = HV[:, 1].max()
            crown = ellipsoid((0, .012, .228), (.046, .058, .05))
            lobe = sub(crown, ellipsoid((0, .012, .29), (.012, .075, .03)), .015)
            def capf(Pq): return smin(dhead(Pq) - .0048, lobe(Pq), .02)
            def edge(Pq):
                y = Pq[:, 1]; zb = .165 - .2 * (y + .09) - .6 * np.maximum(0, y); return zb - Pq[:, 2]
            knot = ellipsoid((0, yb - .002, .135), (.03, .016, .02))
            cf = union(inter(capf, edge, .003), knot, k=.01)
            cf = displace(cf, lambda Pq: fbm(Pq * A([1, 1, .5]), .02, 2, 77) * .001)
            v2, f2, n2 = cached(('futou-mh', VERSION, P.get('age', 40), P.get('slim', .45), q), lambda: mesh(cf, (-.1, -.12, .07), (.1, .14, .3), .0016 if q >= 1 else .0025))
            c2 = np.tile(np.array(P.get('futou_col', (26, 25, 27)), float), (len(v2), 1)) * (1 + .06 * np.sin(v2[:, 2] * 900)[:, None])
            self.add('幞头', v2 + ho, f2, n2, c2, 'gauze', 0, fixed(v2, rig, 'head'))
            self.tailk = yb
            for nm, sx in (('L', 1), ('R', -1)):
                k = ho + [sx * .014, self.tailk + .012, .135]; pts = [k + [sx * .01 * t, .03 * t + .015 * t * t, -.27 * t] for t in np.linspace(0, 1, 14)]
                p3, f3, n3 = fg.ribbon(pts, .034, .0012, up_hint=(sx * .3, 1, 0))
                tb = np.clip((p3[:, 2] - (k[2] - .12)) / -.15, 0, 1)
                bi, bw = blend2(p3, rig, 'tail1.' + nm, 'tail2.' + nm, tb)
                self.add('幞头脚.' + nm, p3, f3, n3, np.array(P.get('futou_col', (26, 25, 27))) * 1.1, 'gauze', 0, (bi, bw))
        # 须、眉
        if P.get('beard', True):
            (bp, bf, bn), (ep, ef, en) = self.mh_beard(rng)
            bc = np.array(P.get('hair', (30, 27, 25)), float)
            jawm = np.clip((self.mouthz - .004 - bp[:, 2]) / .012, 0, 1)
            self.add('须', bp, bf, bn, bc, 'hair', 0, blend2(bp, rig, 'head', 'jaw', jawm))
            self.add('眉', ep, ef, en, bc * 1.05, 'hair', 0, fixed(ep, rig, 'head'))
        # 身与袍
        robe, collar, inner, belt = fg.robe_sdf(L, P)
        rv = .003 if q >= 1 else .005
        v4, f4, n4 = cached(('robe', VERSION, P.get('scale', 1), rv), lambda: mesh(robe, (-.42, -.62, -.01), (.42, .34, .86), rv))
        rc = np.array(P['robe'], float); c4 = np.tile(rc, (len(v4), 1))
        # 布面：细微的经纬明暗与积尘、褶内略暗

        c4 *= (1 + .05 * fbm(v4, .02, 2, 5))[:, None]
        c4 *= (1 - .08 * np.clip((.1 - v4[:, 2]) / .1, 0, 1))[:, None]
        self.add('袍', v4, f4, n4, c4, P.get('robe_kind', 'cloth'), 0, self.w_robe(v4))
        for nm, sd, col, kd in (('领', collar, P.get('collar', rc * .8), 'cloth'), ('中单', inner, P.get('lining', (214, 206, 188)), 'cloth'), ('带', belt, P.get('belt', (52, 34, 24)), 'lacquer')):
            v5, f5, n5 = cached((nm, VERSION, P.get('scale', 1)), lambda sd=sd: mesh(sd, (-.25, -.25, .4), (.25, .25, .86), .002))
            self.add(nm, v5, f5, n5, np.array(col, float), kd, 0, self.w_robe(v5) if nm == '带' else self.w_collar(v5))
        # 手：MakeHuman 的手，从它的腕关节坐标系换到本作的手坐标系
        for nm in ('R', 'L'):
            hv_, hf_, hn_, HW, jn = self.mh['hand.' + nm]
            Rm, o = self.mh_hand_frame(nm, jn)
            Hm = self.Hm[nm]; Rw = Hm[:3, :3] @ Rm.T
            W_ = (Rw @ (hv_ - o).T).T + Hm[:3, 3]; N_ = (Rw @ hn_.T).T
            self.joints = getattr(self, 'joints', {})
            self.joints[nm] = {k: [Rw @ (a - o) + Hm[:3, 3], Rw @ (b - o) + Hm[:3, 3]] for k, (a, b) in jn.items()}
            self.add_fingers(nm)
            c6 = self.mh_handcol(W_, nm)
            self.add('手.' + nm, W_, hf_, N_, c6, 'skin', 40, self.w_mhhand(W_, HW, nm))

    def add_fingers(self, nm):
        r = self.rig
        if 'thumb1.' + nm in r.names: return
        J = self.joints[nm]
        for fn, a in (('thumb', 1), ('index', 2), ('middle', 3), ('ring', 4), ('pinky', 5)):
            for k in range(3):
                h, t = J[f'finger{a}-{k + 1}']
                r.add(f'{fn}{k + 1}.{nm}', 'hand.' + nm if k == 0 else f'{fn}{k}.{nm}', h, t)

    def mh_hand_frame(self, nm, jn):
        """MakeHuman 手的局部坐标：原点腕，X 指向中指根，Z 为手背法线，Y = Z×X。"""
        o = jn['wrist'][0]; X = jn['finger3-1'][0] - o; X /= np.linalg.norm(X)
        Tl = jn['finger2-1'][0] - jn['finger5-1'][0]; Tl = Tl - X * (Tl @ X); Tl /= np.linalg.norm(Tl)
        B = np.cross(X, Tl) if nm == 'R' else np.cross(Tl, X)
        Y = np.cross(B, X); return np.stack([X, Y, B], 1), o

    def mh_skin(self, V, W):
        """MakeHuman 头的肤色：底色、唇、颊、鼻尖、耳廓偏红，须根略青，眼眶微暗，鬓发。"""
        ho = self.headoff; P = self.P; base = np.array(P['skin'], float); c = np.tile(base, (len(V), 1))
        x, y, z = (V - ho).T
        E = [self.mh['eye.L'][0] + self.mhT, self.mh['eye.R'][0] + self.mhT]
        def blob(p, r): return np.exp(-((V - p) ** 2).sum(1) / (r * r))
        lips = np.clip(W['lips'] * 1.6 - .35, 0, 1) * (y + ho[1] < E[0][1] + .0)
        nose = blob(np.array([0, E[0][1] - .045, E[0][2] - .045]), .012)
        cheeks = blob(E[0] + [.012, -.012, -.035], .022) + blob(E[1] + [-.012, -.012, -.035], .022)
        ears = np.clip((np.abs(x) - .06) / .01, 0, 1)
        c += np.outer(nose * .9 + cheeks * .35 + ears * .5, [16, -10, -12])
        c = c * (1 - lips[:, None] * .55) + np.array([168, 96, 88.]) * lips[:, None] * .55
        self.mouthz = float((V[W['lips'] > .5][:, 2]).mean()) if (W['lips'] > .5).any() else E[0][2] - .07
        mz = self.mouthz
        stub = np.clip((mz + .01 - V[:, 2]) / .03, 0, 1) * np.clip((-(V[:, 1] - E[0][1]) + .02) / .03, 0, 1) * (1 - lips)
        c = c * (1 - stub[:, None] * .14) + np.array([95, 90, 86.]) * stub[:, None] * .14
        for e in E: c -= np.outer(blob(e + [0, -.005, 0], .02), [10, 12, 8])
        # 鬓发与颈后发际：幞头边缘以下
        tb = np.clip((np.abs(x) - .066) / .006, 0, 1) * (z > E[0][2] - ho[2] - .005) * (y + ho[1] > E[0][1] + .035)
        nape = np.clip((y - .045) / .012, 0, 1) * (z > E[0][2] - ho[2] - .08) * (z < E[0][2] - ho[2] - .01)
        hw = np.clip(tb + nape, 0, 1); c = c * (1 - hw[:, None]) + np.array([24, 20, 18.]) * hw[:, None]
        return np.clip(c, 0, 255)

    def mh_handcol(self, V, nm):
        c = np.tile(np.array(self.P['skin'], float), (len(V), 1))
        Hm = self.Hm[nm]; loc = (V - Hm[:3, 3]) @ Hm[:3, :3]
        c += np.outer(np.clip((-loc[:, 2]) / .01, 0, 1) * (loc[:, 0] > .02), [8, -4, -3])  # 掌心
        for fn, a in (('thumb', 1), ('index', 2), ('middle', 3), ('ring', 4), ('pinky', 5)):
            h, t = self.joints[nm][f'finger{a}-3']; d = t - h; L = np.linalg.norm(d); d /= L
            q = V - h; al = q @ d; up = q @ Hm[:3, 2]
            nail = (al > L * .25) & (al < L * 1.1) & (np.linalg.norm(q - np.outer(al, d), axis=1) < .0075) & (up > .001)
            c[nail] = c[nail] * .55 + np.array([226, 196, 182.]) * .45
        return np.clip(c, 0, 255)

    def surf_pt(self, V, x, z, back=False):
        m = (np.abs(V[:, 0] - x) < .003) & (np.abs(V[:, 2] - z) < .003)
        if not m.any(): m = (np.abs(V[:, 0] - x) < .008) & (np.abs(V[:, 2] - z) < .008)
        cand = V[m]; return cand[np.argmin(cand[:, 1])] if not back else cand[np.argmax(cand[:, 1])]

    def mh_beard(self, rng):
        V = self.parts[0]['p']; E = [self.mh['eye.L'][0] + self.mhT, self.mh['eye.R'][0] + self.mhT]; ez = E[0][2]; mz = self.mouthz
        roots = []; dirs = []; lens = []
        def root(x, z, inset=.0008):
            p = self.surf_pt(V, x, z); return p + np.array([0, inset, 0])
        for s in (1, -1):   # 八字须
            for i in range(520):
                u = rng.uniform(0, 1) ** .8; x = s * (.002 + .02 * u); z = mz + .011 - .004 * u + rng.uniform(-.002, .002)
                roots.append(root(x, z)); dirs.append((s * (.35 + .3 * u), -.35, -.8 - .4 * u)); lens.append(.009 + .011 * u + rng.uniform(0, .003))
        cz = mz - .036
        clumps = rng.uniform(-1, 1, 40)
        for i in range(1100):   # 颏下山羊须，成绺
            a = np.clip(rng.choice(clumps) + rng.normal(0, .08), -1, 1); x = .013 * a; z = cz + rng.uniform(-.006, .012) - .006 * a * a
            roots.append(root(x, z)); dirs.append((x * 2.5, -.3, -1)); lens.append(.035 + .035 * (1 - abs(a)) + rng.uniform(0, .01))
        for i in range(90):    # 唇下一撮
            x = rng.uniform(-.005, .005); roots.append(root(x, mz - .013)); dirs.append((x * 3, -.35, -1)); lens.append(.01 + rng.uniform(0, .005))
        bp, bf, bn = fg.strands(roots, dirs, lens, .00011, rng, curl=.035, gravity=.16, segs=7, sides=3)
        roots = []; dirs = []; lens = []
        for s, e in ((1, E[0]), (-1, E[1])):  # 眉：沿眉弓
            for i in range(320):
                u = rng.uniform(0, 1); x = e[0] + s * (-.017 + .04 * u); z = ez + .019 + .005 * np.sin(u * np.pi) - .003 * u + rng.uniform(-.0018, .0018)
                roots.append(root(x, z, .0004)); dirs.append((s * 1, -.3, .25 - .45 * u)); lens.append(.0055 + .004 * rng.uniform(0, 1))
        ep, ef, en = fg.strands(roots, dirs, lens, .0001, rng, curl=.02, gravity=.04, segs=3, sides=3)
        return (bp, bf, bn), (ep, ef, en)

    def w_mhhead(self, V, W):
        rig = self.rig; names = ['head', 'jaw', 'lid.L', 'lid.R', 'neck', 'chest']
        lidlo = W['lidlo.L'] + W['lidlo.R']
        Wm = np.stack([W['head'] + lidlo, W['jaw'], W['lid.L'], W['lid.R'], W['neck'], np.zeros(len(V))], 1)
        rest = np.clip(1 - Wm.sum(1), 0, 1); Wm[:, 5] = rest
        top = np.argsort(-Wm, 1)[:, :4]; tw = np.take_along_axis(Wm, top, 1); tw /= tw.sum(1, keepdims=True) + 1e-12
        qq = np.round(tw * 255).astype(int); qq[:, 0] += 255 - qq.sum(1)
        return np.array([rig.idx(b) for b in names])[top].astype('u1'), np.clip(qq, 0, 255).astype('u1')

    def w_mhhand(self, V, HW, nm):
        rig = self.rig; names = []; cols = []
        m = {'lowerarm02': 'fore.' + nm, 'wrist': 'hand.' + nm, 'metacarpal1': 'hand.' + nm, 'metacarpal2': 'hand.' + nm, 'metacarpal3': 'hand.' + nm, 'metacarpal4': 'hand.' + nm}
        for a, fn in ((1, 'thumb'), (2, 'index'), (3, 'middle'), (4, 'ring'), (5, 'pinky')):
            for k in range(1, 4): m[f'finger{a}-{k}'] = f'{fn}{k}.{nm}'
        acc = {}
        for g, b in m.items(): acc[b] = acc.get(b, 0) + HW[g]
        names = list(acc.keys()); Wm = np.stack([acc[b] for b in names], 1)
        rest = np.clip(1 - Wm.sum(1), 0, 1); Wm[:, names.index('fore.' + nm)] += rest
        top = np.argsort(-Wm, 1)[:, :4]; tw = np.take_along_axis(Wm, top, 1); tw /= tw.sum(1, keepdims=True) + 1e-12
        qq = np.round(tw * 255).astype(int); qq[:, 0] += 255 - qq.sum(1)
        return np.array([rig.idx(b) for b in names])[top].astype('u1'), np.clip(qq, 0, 255).astype('u1')

    def add(self, name, p, f, n, col, kind, aux, w):
        col = np.asarray(col, float)
        if col.ndim == 1: col = np.tile(col, (len(p), 1))
        self.parts.append(dict(name=name, p=np.asarray(p, 'f4'), f=np.asarray(f, 'i4'), n=np.asarray(n, 'f4'), col=col, kind=kind,
                               aux=aux, bi=w[0], bw=w[1]))

    # ------------------------------------------------ 权重
    def w_head(self, V, v, E):
        rig = self.rig; z = v[:, 2]; y = v[:, 1]; x = v[:, 0]
        bones = ['chest', 'neck', 'head', 'jaw', 'lid.L', 'lid.R']
        ex = np.ones((len(V), len(bones)))
        neckw = np.clip((.06 - z) / .1, 0, 1)
        jawm = np.clip((.046 - z) / .012, 0, 1) * np.clip((-y - .005) / .03, 0, 1) * np.clip((.06 - np.abs(x)) / .02, 0, 1)
        out_i = np.zeros((len(V), 4), 'u1'); out_w = np.zeros((len(V), 4), 'u1')
        wh = 1 - neckw; wn = neckw * np.clip((z + .06) / .06, 0, 1); wc = neckw - wn
        wj = jawm * wh; wh = wh - wj
        lids = []
        for e, nm in zip(E, ('lid.L', 'lid.R')):
            d = np.sqrt((x - e[0]) ** 2 + (y - e[1]) ** 2 + (z - e[2]) ** 2)
            m = np.clip((.0158 - d) / .002, 0, 1) * np.clip((z - e[2] - .0005) / .002, 0, 1) * (y < e[1] - .004)
            lids.append(m)
        wl = [m * wh for m in lids]; wh = wh - wl[0] - wl[1]
        Wm = np.stack([wc, wn, wh, wj, wl[0], wl[1]], 1)
        top = np.argsort(-Wm, 1)[:, :4]; tw = np.take_along_axis(Wm, top, 1); tw /= tw.sum(1, keepdims=True) + 1e-12
        qq = np.round(tw * 255).astype(int); qq[:, 0] += 255 - qq.sum(1)
        return np.array([rig.idx(b) for b in bones])[top].astype('u1'), np.clip(qq, 0, 255).astype('u1')

    def w_robe(self, P):
        rig = self.rig; z = P[:, 2]
        bones = ['root', 'spine', 'chest', 'clav.L', 'upper.L', 'fore.L', 'sleeve.L', 'clav.R', 'upper.R', 'fore.R', 'sleeve.R']
        ex = np.ones((len(P), len(bones)))
        low = np.clip((.36 - z) / .08, 0, 1)
        armside = np.maximum(np.clip((np.abs(P[:, 0]) - .12) / .05, 0, 1), (P[:, 1] < -.1).astype(float))
        for j, b in enumerate(bones):
            if b != 'root': ex[:, j] *= (1 - low * (1 - np.clip(armside, 0, 1) * (z > .3)))
            if b.endswith('.L'): ex[:, j] *= (P[:, 0] > -.02)
            if b.endswith('.R'): ex[:, j] *= (P[:, 0] < .02)
            if b.startswith('sleeve'): ex[:, j] *= .6
        return weights(P, rig, bones, 4.0, extra=ex + 1e-9)

    def w_collar(self, P):
        return weights(P, self.rig, ['chest', 'neck'], 6.0)

    def w_hand(self, P, nm):
        rig = self.rig; bones = ['fore.' + nm, 'hand.' + nm] + [f'{fn}{k}.{nm}' for fn in ('thumb', 'index', 'middle', 'ring', 'pinky') for k in (1, 2, 3)]
        ex = np.ones((len(P), len(bones)))
        Hm = self.Hm[nm]; loc = (P - Hm[:3, 3]) @ Hm[:3, :3]
        palm = np.clip((.09 - loc[:, 0]) / .02, 0, 1)
        for j, b in enumerate(bones):
            if b.startswith('fore'): ex[:, j] = np.clip((-.01 - loc[:, 0]) / .03, 0, 1) * 4 + 1e-6
            elif b.startswith('hand'): ex[:, j] = 1 + palm * 30
            elif not b.startswith('thumb'): ex[:, j] = 1 - palm * .98
        return weights(P, rig, bones, 4.0, extra=ex)
