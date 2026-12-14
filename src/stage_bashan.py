# 夜雨寄北 | 今夜·巴山：把屋、院、池、植物、山、屋里的人和器物放进同一个 SceneOut。
# 屋在原点（正面朝 -Y），诗人坐在右次间（x≈+2），面朝 -X，窗在他左手边（前墙 y=-2.2），烛在他右前方，影子落在窗纸上。
import numpy as np
from meshkit import Kit
import arch, yard as st, plants as pl, props as pr
from sdf import mesh, cyl
from person import cached

def rz(a):
    c, s = np.cos(a), np.sin(a); M = np.eye(4); M[:2, :2] = [[c, -s], [s, c]]; return M

class Bashan:
    def __init__(self, S, rng=None, quality=1, light_only=False):
        self.S = S; self.rng = rng or np.random.default_rng(853); self.q = quality
        self.house = arch.House(); self.house.roof()
        self.house.kit.emit(S)
        k = Kit(); self.steps = st.courtyard(k, self.rng); k.emit(S)
        self.water_mesh = S.mesh(*st.water_mesh(), (30, 40, 38), 'water')
        k = Kit(); self.H, self.lights_far = st.mountains(k, self.rng); k.emit(S)
        self.plants()
        self.room()
        # 檐下的纸灯笼：门与右窗之间
        H = self.house; self.lantern_c = np.array([1.0, -H.D / 2 - .62, H.plat + 2.42])
        for (v, f, n, c, kd) in pr.lantern(self.lantern_c): S.static(S.mesh(v, f, n, c, kd))
        k = Kit(); k.cyl(self.lantern_c + [0, 0, .18], [self.lantern_c[0], self.lantern_c[1], H.plat + H.H + .3], .003, 5, col=(60, 44, 30), kind='wood'); k.emit(S)

    # ---------------------------------------------- 植物（会摆动）
    def plants(self):
        S = self.S; rng = self.rng
        groups = []
        k = Kit()
        for p, h, n in (((3.05, -3.55), 2.1, 10), ((3.95, -4.25), 1.7, 8), ((2.25, -4.6), 1.35, 6)):
            pl.banana(k, (p[0], p[1], st.ground_z(p[0], p[1])), rng, h, n)
        groups.append((k, (3.0, -3.8, .5), .035, .02, .35))
        k = Kit()
        for i in range(34):
            x = -8.2 + rng.uniform(0, 3.2); y = -11.8 + rng.uniform(0, 9)
            pl.bamboo(k, (x, y, st.ground_z(x, y)), rng, rng.uniform(4.5, 7.5), rng.uniform(.022, .038))
        groups.append((k, (-7, -7, 0), .12, .01, .22))
        k = Kit(); wz = st.WATER0
        for i in range(26):
            a = rng.uniform(0, 2 * np.pi); r = np.sqrt(rng.uniform(.0, .8))
            x = st.POND_C[0] + st.POND_AX[0] * r * np.cos(a) * .9; y = st.POND_C[1] + st.POND_AX[1] * r * np.sin(a) * .9
            if abs(np.angle(np.exp(1j * (a - st.STEP_TH)))) < .5 and r > .5: continue
            pl.lotus_dead(k, (x, y), rng, wz)
        groups.append((k, (st.POND_C[0], st.POND_C[1], 0), .012, .012, .3))
        k = Kit()
        pl.grass(k, (st.POND_C[0], st.POND_C[1]), 1.9, 160, rng, st.ground_z)
        pl.grass(k, (-6.5, -6), 1.5, 120, rng, st.ground_z, hmax=.35)
        pl.grass(k, (6, -9), 2.0, 100, rng, st.ground_z, hmax=.3)
        groups.append((k, (0, -6, 0), .02, .01, .5))
        k = Kit(); pl.fallen_leaves(k, (1.5, -5), 2.2, 260, rng, st.ground_z); pl.fallen_leaves(k, (-2.5, -4.2), 1.4, 120, rng, st.ground_z); k.emit(S)
        for k, anc, amp, fl, fr in groups:
            for (kind, name), (P, F, N, C, X) in k.arrays().items():
                m = S.mesh(P, F, N, C, kind, aux=X)
                S.swaying(m, np.eye(4), [anc[0], anc[1], anc[2], 1, rng.uniform(0, 6), amp, fl, fr] + [0] * 8)

    # ---------------------------------------------- 屋里：诗人所在的右次间
    def room(self):
        S = self.S; H = self.house; plz = H.plat
        k = Kit()
        # 木地板、草席、隔断
        def fl(u, v): return np.stack([1.0 + u * 2.0, -2.15 + v * 4.3, np.full_like(u, plz + .005)], -1)
        k.grid(fl, 30, 60, lambda P: np.outer(1 + .08 * np.sin(P[:, 1] * 40) * np.sin(P[:, 0] * 3) + .06 * np.sin(P[:, 0] * 1.3 + np.floor(P[:, 1] / .18) * 2.1), [104, 76, 54]), 'wood', name='地板')
        def ml(u, v): return np.stack([1.1 + u * 1.6, -2.05 + v * 1.5, np.full_like(u, plz + .012)], -1)
        P_ = None
        k.grid(ml, 90, 100, lambda P: pr.mat_colors(P), 'mat', name='席')
        H.kit = Kit(); H._wall((1.0, -2.2), (1.0, 2.2), plz, plz + H.H + .3, .1); H.kit.emit(S)
        k.emit(S)
        # 案与器物：诗人面朝 -X，案在他前面
        self.place = np.array(rz(np.pi / 2)); self.place[:3, 3] = (1.55, -1.38, plz + .012)
        T = self.place
        def put(v, n, Mloc=np.eye(4)):
            M = T @ Mloc; return (v @ M[:3, :3].T + M[:3, 3]), n @ M[:3, :3].T
        DESK = .33
        v, f, n = cached(('desk', pr.V_), lambda: mesh(pr.desk(np.array([0, -.5, 0])), (-.5, -.76, -.01), (.5, -.24, .34), .003))
        P, N = put(v, n); S.static(S.mesh(P, f, N, (34, 20, 16), 'lacquer'))
        cs = np.array([.27, -.55, DESK])
        v, f, n = pr.candlestick(cs); P, N = put(v, n); S.static(S.mesh(P, f, N, (226, 224, 214), 'glaze'))
        cb = cs + [0, 0, .196]; ch = .07
        v, f, n = cached(('candle', pr.V_), lambda: mesh(pr.candle(cb, ch), cb - [.02, .02, .002], cb + [.02, .02, ch + .006], .0005))
        P, N = put(v, n); S.static(S.mesh(P, f, N, (232, 206, 150), 'wax'))
        (wv, wf, wn), wtip = cached(('wick', pr.V_), lambda: pr.wick(cb + [0, 0, ch - .003], .02, .7, .0024))
        P, N = put(wv, wn); S.static(S.mesh(P, wf, N, (18, 14, 12), 'wick'))
        self.flame_base = (T @ np.r_[wtip + [0, 0, .001], 1])[:3]
        v, f, n = cached(('ink', pr.V_), lambda: mesh(pr.inkstone((-.25, -.6, DESK), .25), (-.35, -.72, DESK - .002), (-.15, -.48, DESK + .05), .0008))
        P, N = put(v, n); S.static(S.mesh(P, f, N, (48, 46, 44), 'stone'))
        self.letter_tex = S.texture(pr.letter_texture(['君問歸期未有期', '巴山夜雨漲秋池', '何當共剪西窗燭', '卻話巴山夜雨時'], reveal=.62))
        pw, ph = .40, .27; pc = np.array([-.02, -.47, DESK + .0006])
        I, J = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 28), indexing='ij')
        Pp = np.stack([pc[0] - pw / 2 + I * pw, pc[1] - ph / 2 + J * ph, np.full_like(I, pc[2]) + .0015 * np.sin(I * 3) * J], -1).reshape(-1, 3)
        a = (np.arange(40)[:, None] * 28 + np.arange(27)[None, :]).ravel(); Fp = np.concatenate([np.stack([a, a + 28, a + 1], 1), np.stack([a + 1, a + 28, a + 29], 1)])
        P, N = put(Pp, np.tile([0, 0, 1.], (len(Pp), 1)))
        S.static(S.mesh(P, Fp, N, (255, 255, 255), 'letter', uv=np.stack([1 - I.ravel(), 1 - J.ravel()], -1), tex=self.letter_tex))
        # 屋里的其余陈设：书箱、行囊、挂在墙上的蓑衣与斗笠（远行人的东西）
        k = Kit(); rng = self.rng
        def wp(x, y, z): return (T @ np.r_[x, y, z, 1])[:3]
        k.box(wp(-.65, .45, .22), (.22, .32, .22), np.array(rz(np.pi / 2))[:3, :3], col=(70, 44, 30), kind='lacquer', name='书箱')
        for i in range(5): k.box(wp(-.65, .45, .45 + i * .03), (.12, .18, .012), np.array(rz(np.pi / 2 + rng.normal(0, .1)))[:3, :3], col=(200, 186, 150), kind='letter', name='书')
        k.emit(S)
        bundle = cached(('bundle', 1), lambda: mesh(__import__('sdf').displace(__import__('sdf').ellipsoid((0, 0, .14), (.24, .18, .15)), lambda P: __import__('sdf').fbm(P, .05, 2, 3) * .02), (-.3, -.25, -.02), (.3, .25, .32), .008))
        v, f, n = bundle; P, N = put(v, n, np.array([[1, 0, 0, .75], [0, 1, 0, .55], [0, 0, 1, 0], [0, 0, 0, 1.]]))
        S.static(S.mesh(P, f, N, (120, 96, 70), 'cloth'))
        self.window = H.windows[[w['side'] for w in H.windows].index('R')]
