# 夜雨寄北 | 他日·西窗：北方宅中的西屋。西墙开宽直棂窗，窗纸卷起，月从西窗外落下，窗棂的影子落在席上。
# 屋放在世界 x=+400 处，局部坐标：屋中心原点，西墙在 -X，月在西边低空。
import numpy as np
from meshkit import Kit
import arch, props as pr, plants as pl
from sdf import mesh, cyl
from person import cached

ORIGIN = np.array([400.0, 0.0, 0.0])

def rz(a):
    c, s = np.cos(a), np.sin(a); M = np.eye(4); M[:2, :2] = [[c, -s], [s, c]]; return M

class Xichuang:
    def __init__(self, S, rng=None):
        self.S = S; self.rng = rng or np.random.default_rng(855); O = ORIGIN
        k = Kit(); self.k = k; plz = .45; self.plz = plz
        W, D, Hh = 5.2, 4.6, 3.0
        # 地面（室外）与台基
        def gr(u, v): return np.stack([O[0] - 30 + u * 60, O[1] - 30 + v * 60, np.full_like(u, 0.0) + .03 * np.sin(u * 40) * np.sin(v * 37)], -1)
        k.grid(gr, 120, 120, lambda P: np.outer(1 + .1 * np.sin(P[:, 0] * 3.1) * np.sin(P[:, 1] * 2.3), [88, 80, 66]), 'earth', name='院')
        k.box(O + [0, 0, plz / 2], (W / 2 + .5, D / 2 + .5, plz / 2), col=(120, 116, 108), kind='stone')
        # 室内地板与席
        def fl(u, v): return np.stack([O[0] - W / 2 + u * W, O[1] - D / 2 + v * D, np.full_like(u, plz + .004)], -1)
        k.grid(fl, 60, 60, lambda P: np.outer(1 + .07 * np.sin(P[:, 1] * 35) + .05 * np.sin(np.floor((P[:, 0] - O[0]) / .2) * 2.7), [118, 86, 60]), 'wood', name='地板')
        # 墙：北、南、东实墙；西墙中间开宽窗
        def wall(a, b, z0, z1, t=.14, holes=()):
            a = np.array(a, float) + O[:2]; b = np.array(b, float) + O[:2]; d = b - a; L = np.linalg.norm(d); dn = d / L; nrm = np.array([-dn[1], dn[0]])
            for s in (-1, 1):
                def fn(u, v, s=s):
                    p2 = a + np.outer(u * L, dn) + np.outer(np.full_like(u, s * t / 2), nrm); return np.stack([p2[:, 0], p2[:, 1], z0 + v * (z1 - z0)], -1)
                P_ = None
                nu, nv = max(2, int(L / .1)), max(2, int((z1 - z0) / .1))
                u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij'); u = u.ravel(); v = v.ravel()
                keep = np.ones(len(u), bool)
                P = fn(u, v); N = np.tile([s * nrm[0], s * nrm[1], 0], (len(P), 1))
                A_ = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]).ravel()
                F = np.concatenate([np.stack([A_, A_ + nv, A_ + 1], 1), np.stack([A_ + 1, A_ + nv, A_ + nv + 1], 1)])
                if holes:
                    cu = (u[F].mean(1)) * L; cz = z0 + (v[F].mean(1)) * (z1 - z0); m = np.ones(len(F), bool)
                    for (h0, h1, hz0, hz1) in holes: m &= ~((cu > h0) & (cu < h1) & (cz > hz0) & (cz < hz1))
                    F = F[m]
                if s < 0: F = F[:, ::-1]
                col = np.outer(1 + .03 * np.sin(P[:, 0] * 17 + P[:, 2] * 9), (214, 206, 188))
                k.add('plaster', P, F, N, col, 0, '墙')
        wall((-W / 2, D / 2), (W / 2, D / 2), plz, plz + Hh)
        wall((W / 2, D / 2), (W / 2, -D / 2), plz, plz + Hh)
        wall((W / 2, -D / 2), (-W / 2, -D / 2), plz, plz + Hh)
        win_w, win_z0, win_z1 = 2.4, plz + .75, plz + 2.35
        wall((-W / 2, -D / 2), (-W / 2, D / 2), plz, plz + Hh, holes=((D / 2 - win_w / 2, D / 2 + win_w / 2, win_z0, win_z1),))
        # 天花：露明的椽与梁
        for x in np.arange(-W / 2 + .2, W / 2, .3): k.box(O + [x, 0, plz + Hh + .08], (.04, D / 2, .05), col=(88, 60, 40), kind='wood')
        for y in (-1.2, 0, 1.2): k.box(O + [0, y, plz + Hh + .02], (W / 2, .1, .12), col=(80, 54, 36), kind='wood')
        k.grid(lambda u, v: np.stack([O[0] - W / 2 + u * W, O[1] - D / 2 + v * D, np.full_like(u, plz + Hh + .14)], -1), 20, 20, (110, 82, 58), 'wood', name='望板')
        # 西窗：直棂、窗框，窗纸卷起在上方（一卷）
        xw = O[0] - W / 2; cy = O[1]
        for z in (win_z0, win_z1): k.box((xw, cy, z), (.1, win_w / 2 + .05, .04), col=(84, 56, 38), kind='wood')
        for s in (-1, 1): k.box((xw, cy + s * win_w / 2, (win_z0 + win_z1) / 2), (.1, .05, (win_z1 - win_z0) / 2), col=(84, 56, 38), kind='wood')
        nb = 15; R45 = np.array(rz(np.pi / 4))[:3, :3]
        for i in range(nb):
            y = cy - win_w / 2 + (i + .5) * win_w / nb
            k.box((xw, y, (win_z0 + win_z1) / 2), (.024, .024, (win_z1 - win_z0) / 2 - .03), R45, col=(84, 56, 38), kind='wood')
        k.cyl((xw + .08, cy - win_w / 2, win_z1 - .07), (xw + .08, cy + win_w / 2, win_z1 - .07), .045, 16, col=(226, 214, 186), kind='letter')
        self.window = dict(x=xw, y=cy, w=win_w, z0=win_z0, z1=win_z1)
        # 榻、几、屏风、书架、灯台
        bx, by = O[0] - .9, O[1] + .0
        k.box((bx, by, plz + .2), (.75, 1.0, .2), col=(70, 40, 28), kind='lacquer')
        for sx in (-1, 1):
            for sy in (-1, 1): k.box((bx + sx * .7, by + sy * .95, plz + .1), (.05, .05, .1), col=(50, 30, 22), kind='lacquer')
        def ml(u, v): return np.stack([bx - .73 + u * 1.46, by - .98 + v * 1.96, np.full_like(u, plz + .405)], -1)
        k.grid(ml, 70, 90, lambda P: pr.mat_colors(P, (186, 158, 104)), 'mat', name='席')
        self.seat_z = plz + .41
        self.table_c = np.array([bx, by, self.seat_z])
        v, f, n = cached(('tea-table', 1), lambda: mesh(pr.desk(np.array([0, 0, 0]), w=.62, d=.42, h=.27), (-.35, -.25, -.01), (.35, .25, .28), .003))
        k.add('lacquer', v @ np.array(rz(np.pi / 2))[:3, :3].T + self.table_c, f, n @ np.array(rz(np.pi / 2))[:3, :3].T, (90, 34, 24))
        tz = self.seat_z + .27
        # 屏风：东侧，三扇，绢面
        for i, a in enumerate((-.35, 0, .35)):
            c = O + np.array([.9 + .4 * np.sin(a), -.1 + i * .62 - .62, plz + .95])
            Rr = np.array(rz(np.pi / 2 + a))[:3, :3]
            k.box(c, (.31, .025, .92), Rr, col=(64, 40, 28), kind='lacquer')
            k.box(c + Rr @ [0, -.03, .05], (.27, .006, .78), Rr, col=(196, 182, 150), kind='silk')
        # 书架
        for j in range(4):
            k.box(O + [1.9, 1.9, plz + .3 + j * .45], (.5, .18, .02), col=(92, 62, 40), kind='wood')
            for i in range(7):
                k.cyl(O + [1.5 + i * .12, 1.82, plz + .38 + j * .45], O + [1.5 + i * .12, 1.98, plz + .38 + j * .45], .035, 10, col=(200 - 20 * (i % 3), 184 - 14 * (i % 2), 150), kind='letter')
        for s in (-1, 1): k.box(O + [1.9 + s * .5, 1.9, plz + .85], (.02, .18, .85), col=(92, 62, 40), kind='wood')
        k.emit(S)
        # 几上：烛台、烛、茶碗与托、交股剪
        cs = self.table_c + [0, -.12, .27]
        v, f, n = pr.candlestick(cs); S.static(S.mesh(v, f, n, (222, 220, 212), 'glaze'))
        cb = cs + [0, 0, .196]; ch = .1
        v, f, n = cached(('candle2', pr.V_), lambda: mesh(pr.candle(cb - cs, ch, seed=8), (cb - cs) - [.02, .02, .002], (cb - cs) + [.02, .02, ch + .006], .0005))
        S.static(S.mesh(v + cs, f, n, (236, 214, 166), 'wax'))
        (wv, wf, wn), wtip = cached(('wick2', pr.V_), lambda: pr.wick(np.array([0, 0, ch - .003]), .012, .25, .0))
        S.static(S.mesh(wv + cb, wf, wn, (18, 14, 12), 'wick')); self.flame_base = wtip + cb + [0, 0, .001]
        for j, y in enumerate((.13, -.02)):
            P, F, N = pr.lathe([(0, 0), (.03, 0), (.032, .004), (.05, .012), (.07, .03), (.075, .045), (.071, .046), (.066, .032), (.03, .01), (0, .01)], self.table_c + [.12 - .24 * j, y + .05, .27], 40)
            S.static(S.mesh(P, F, N, (232, 230, 222), 'glaze'))
            P, F, N = pr.lathe([(0, 0), (.06, 0), (.065, .006), (.045, .01), (0, .01)], self.table_c + [.12 - .24 * j, y + .05, .265], 32)
            S.static(S.mesh(P, F, N, (96, 40, 26), 'lacquer'))
        self.scissors_rest = self.table_c + [.05, -.2, .275]
        # 窗外：梧桐、院墙、远处屋脊
        k2 = Kit()
        tx, ty = O[0] - W / 2 - 4.5, O[1] + 1.2
        k2.cyl((tx, ty, 0), (tx + .1, ty, 3.2), .14, 14, col=(94, 98, 80), kind='bark', r2=.11)
        rng = self.rng
        for i in range(9):
            a = rng.uniform(0, 2 * np.pi); e = np.array([tx + .1, ty, 3.2]); d = np.array([np.cos(a), np.sin(a), rng.uniform(.5, 1.4)]); d /= np.linalg.norm(d)
            b = e + d * rng.uniform(1.2, 2.4); k2.cyl(e, b, .06, 8, col=(90, 94, 76), kind='bark', r2=.025)
            for j in range(rng.integers(2, 5)):
                q = e + (b - e) * rng.uniform(.5, 1); dd = d + rng.normal(0, .5, 3); dd /= np.linalg.norm(dd); k2.cyl(q, q + dd * rng.uniform(.5, 1.1), .022, 6, col=(90, 94, 76), kind='bark', r2=.008)
                for m in range(rng.integers(1, 4)):  # 残留的几片大叶
                    lc = q + dd * rng.uniform(.4, 1.0); pl._bamboo_leaf(k2, lc, rng.normal(0, 1, 3) * [1, 1, .3] + [0, 0, -1], .22, rng, 0, '梧桐叶')
        for (x0, y0, x1, y1) in ((-14, -10, -14, 10),):
            for yy in np.arange(y0, y1, 2.0):
                k2.box(O + [x0, yy + 1, 1.0], (.17, 1.0, 1.0), col=(196, 190, 176), kind='plaster'); k2.box(O + [x0, yy + 1, 2.08], (.3, 1.02, .07), col=(70, 72, 74), kind='tile')
        for i in range(4):
            k2.box(O + [-26 - i * 7, rng.uniform(-12, 12), 3 + i], (2.5, 4, .25), np.array(rz(.3))[:3, :3], col=(46, 48, 52), kind='tile')
        k2.emit(S)
        # 两人的位置：诗人坐几北侧面朝南（-Y），君坐几南侧面朝北；西窗在两人的一侧（-X）
        self.place_poet = np.array(rz(0.0)); self.place_poet[:3, 3] = self.table_c + [0, .62, 0]
        self.place_jun = np.array(rz(np.pi)); self.place_jun[:3, 3] = self.table_c + [0, -.6, 0]
        self.moon_dir = np.array([-1.0, .18, .78]); self.moon_dir /= np.linalg.norm(self.moon_dir)
