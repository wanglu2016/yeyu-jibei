# 夜雨寄北 | 巴山的屋：台基、柱、柱础、额枋、阑额上的斗、槛墙、直棂窗（窗纸）、板门、悬山顶（椽、板瓦、筒瓦、瓦当、滴水、正脊、鸱尾）。
# 局部坐标：屋的中心在原点地面，正面朝 -Y（院子），面阔沿 X。单位米。推演的形制见 notes/history.md。
import numpy as np
from meshkit import Kit

WOOD = (112, 72, 48); WOOD_D = (78, 50, 34); PLASTER = (206, 198, 180); STONE = (122, 118, 110); TILE = (74, 76, 78); PAPER = (232, 222, 196)

class House:
    def __init__(self, W=6.0, D=4.4, H=2.9, plat=.42, eave=1.15, seed=11, door=True, windows=('L', 'R')):
        self.W, self.D, self.H, self.plat, self.eave = W, D, H, plat, eave
        self.rng = np.random.default_rng(seed); self.kit = Kit(); self.windows = []; self.drips = []
        self.door = door; self.winsides = windows
        self.build()

    def build(self):
        k = self.kit; rng = self.rng; W, D, H, pl = self.W, self.D, self.H, self.plat
        # 台基：石块砌边，顶面铺石板
        pw, pd = W / 2 + .7, D / 2 + .7
        nx = int(2 * pw / .6); ny = int(2 * pd / .6)
        for i in range(nx):
            for j in range(ny):
                x = -pw + (i + .5) * 2 * pw / nx; y = -pd + (j + .5) * 2 * pd / ny
                k.box((x, y, pl - .03), (pw / nx - .004, pd / ny - .004, .03), col=STONE, kind='stone', rng=rng, jitter=.08, aux=0)
        for s in (-1, 1):
            for i in range(nx):
                x = -pw + (i + .5) * 2 * pw / nx
                k.box((x, s * (pd - .06), (pl - .06) / 2), (pw / nx - .006, .06, (pl - .06) / 2), col=STONE, kind='stone', rng=rng, jitter=.1)
            for j in range(ny):
                y = -pd + (j + .5) * 2 * pd / ny
                k.box((s * (pw - .06), y, (pl - .06) / 2), (.06, pd / ny - .006, (pl - .06) / 2), col=STONE, kind='stone', rng=rng, jitter=.1)
        k.box((0, 0, (pl - .06) / 2), (pw - .12, pd - .12, (pl - .06) / 2), col=(96, 90, 80), kind='earth')
        # 踏道：正中三级
        for i in range(3):
            h = pl * (3 - i) / 3; k.box((0, -pd - .18 - .3 * (2 - i) + .3, h / 2), (.75, .15 + .0, h / 2), col=STONE, kind='stone', rng=rng, jitter=.06)
        # 柱网：面阔三间、进深两间
        xs = np.linspace(-W / 2, W / 2, 4); ys = np.linspace(-D / 2, D / 2, 3)
        self.cols = []
        for x in xs:
            for y in ys:
                if abs(y) < 1e-6 and abs(abs(x) - W / 2) > 1e-6: continue  # 中缝不立金柱
                k.cyl((x, y, pl), (x, y, pl + H), .13, 20, col=WOOD, kind='wood', r2=.115)
                # 覆盆柱础
                from props import lathe
                P, F, N = lathe([(0, 0), (.24, 0), (.24, .04), (.2, .07), (.15, .09), (0, .09)], (x, y, pl - .005), 24)
                k.add('stone', P, F, N, (130, 126, 118)); self.cols.append((x, y))
        # 阑额、柱头枋、斗
        for y in (-D / 2, D / 2):
            k.box((0, y, pl + H - .12), (W / 2 + .1, .09, .12), col=WOOD_D, kind='wood')
            for x in xs:
                k.box((x, y, pl + H + .07), (.16, .16, .07), col=WOOD_D, kind='wood')
            for x in (xs[:-1] + xs[1:]) / 2:
                k.box((x, y, pl + H + .05), (.1, .1, .05), col=WOOD_D, kind='wood')
        for x in (-W / 2, W / 2):
            k.box((x, 0, pl + H - .12), (.09, D / 2 + .1, .12), col=WOOD_D, kind='wood')
        k.box((0, 0, pl + H + .2), (W / 2 + .2, D / 2 + .1, .06), col=WOOD_D, kind='wood')  # 檐檩下的平枋
        # 墙：后墙、两山墙抹白灰；正面：中间板门，两次间槛墙加直棂窗
        t = .12
        for x0, x1 in ((xs[0], xs[1]), (xs[1], xs[2]), (xs[2], xs[3])):
            self._wall((x0, D / 2), (x1, D / 2), pl, pl + H - .24, t)
        for y0, y1 in ((ys[0], ys[1]), (ys[1], ys[2])):
            self._wall((-W / 2, y0), (-W / 2, y1), pl, pl + H - .24, t); self._wall((W / 2, y0), (W / 2, y1), pl, pl + H - .24, t)
        y = -D / 2
        for side, (x0, x1) in (('L', (xs[0], xs[1])), ('C', (xs[1], xs[2])), ('R', (xs[2], xs[3]))):
            cx = (x0 + x1) / 2; w = (x1 - x0) - .26
            if side == 'C' and self.door:
                for s in (-1, 1):  # 两扇板门，门钉
                    k.box((cx + s * w / 4, y, pl + (H - .24) / 2 - .05), (w / 4 - .01, .03, (H - .24) / 2 - .06), col=(96, 60, 40), kind='wood')
                    for a in range(5):
                        for b in range(3):
                            k.cyl((cx + s * (w / 4) + (b - 1) * .14, y - .03, pl + .35 + a * .42), (cx + s * (w / 4) + (b - 1) * .14, y - .045, pl + .35 + a * .42), .016, 8, col=(60, 50, 40), kind='iron')
                k.box((cx, y, pl + H - .3), (w / 2, .06, .06), col=WOOD_D, kind='wood')
                k.box((cx, y, pl + .05), (w / 2, .08, .05), col=WOOD_D, kind='wood')
                continue
            sill = pl + .9
            self._wall((x0 + .13, y), (x1 - .13, y), pl, sill, t + .04)
            self._window(cx, y, w, sill, pl + H - .3, side)

    def _wall(self, a, b, z0, z1, t):
        k = self.kit; a = np.array(a, float); b = np.array(b, float); d = b - a; L = np.linalg.norm(d)
        c = (a + b) / 2; ang = np.arctan2(d[1], d[0]); R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
        # 抹灰墙面细分，让烘焙光有足够顶点
        nu = max(2, int(L / .12)); nv = max(2, int((z1 - z0) / .12))
        for s in (-1, 1):
            def fn(u, v, s=s):
                q = np.stack([(u - .5) * L, np.full_like(u, s * t / 2), z0 + v * (z1 - z0)], -1) @ R.T; return q + [c[0], c[1], 0]
            def colf(P):
                n = np.sin(P[:, 0] * 23 + P[:, 2] * 7) * np.sin(P[:, 1] * 19 - P[:, 2] * 11)
                stain = np.clip((z0 + .5 - P[:, 2]) / .5, 0, 1) * .25
                return np.outer(1 + .03 * n - stain, PLASTER)
            k.grid(fn, nu, nv, colf, 'plaster')
        k.box((c[0], c[1], z1 + .02), (L / 2, t / 2 + .01, .02), R, col=WOOD_D, kind='wood')

    def _window(self, cx, y, w, z0, z1, side):
        """直棂窗：窗框、竖棂（外），窗纸（内，法线朝外）。"""
        k = self.kit; h = z1 - z0
        k.box((cx, y - .02, z0 + .03), (w / 2 + .04, .07, .03), col=WOOD_D, kind='wood')
        k.box((cx, y - .02, z1 - .03), (w / 2 + .04, .07, .03), col=WOOD_D, kind='wood')
        for s in (-1, 1): k.box((cx + s * (w / 2 + .01), y - .02, (z0 + z1) / 2), (.04, .07, h / 2), col=WOOD_D, kind='wood')
        nb = int(w / .1)
        for i in range(nb):
            x = cx - w / 2 + (i + .5) * w / nb
            # 破子棂：方木转 45 度，尖朝外
            R = np.array([[np.cos(.785), -np.sin(.785), 0], [np.sin(.785), np.cos(.785), 0], [0, 0, 1]])
            k.box((x, y - .045, (z0 + z1) / 2), (.019, .019, h / 2 - .05), R, col=WOOD_D, kind='wood')
        # 窗纸：细分网格，法线朝外（-Y）
        nu, nv = max(2, int(w / .05)), max(2, int(h / .05))
        def fn(u, v): return np.stack([cx - w / 2 + u * w, np.full_like(u, y + .005), z0 + .06 + v * (h - .12)], -1)
        k.grid(fn, nu, nv, lambda P: np.outer(1 + .04 * np.sin(P[:, 0] * 90) * np.sin(P[:, 2] * 70), PAPER), 'window', name='paper' + side)
        # 网格的法线方向：fn 的 du×dv = (+x)×(+z) = -y ✓ 朝外
        self.windows.append(dict(c=np.array([cx, y + .005, (z0 + z1) / 2]), u=np.array([w / 2, 0, 0]), v=np.array([0, 0, (h - .12) / 2]), side=side))

    def roof(self):
        """悬山顶：前后两坡，略带举折的凹曲面；板瓦槽与筒瓦相间，檐口瓦当、滴水；正脊与鸱尾；檐下椽。"""
        k = self.kit; W, D, H, pl, ev = self.W, self.D, self.H, self.plat, self.eave
        ze = pl + H + .32; zr = ze + (D / 2 + ev) * .5; over = .55  # 两山出际
        half = W / 2 + over; rng = self.rng
        def slope(s, side):
            y = side * s * (D / 2 + ev); z = zr - (zr - ze) * (1 - (1 - s) ** 1.35) / (1 - 0) ; return y, z
        pitch = .26
        nrow = int(2 * half / pitch)
        for side in (-1, 1):
            ss = np.linspace(.0, 1.0, 40)
            # 望板（瓦下的底面），也是屋檐下看到的面
            def fnb(u, v, side=side):
                y, z = slope(v, side); return np.stack([-half + u * 2 * half, y, z - .05], -1)
            k.grid(fnb, 30, 20, (88, 66, 50), 'wood')
            for i in range(nrow):
                x = -half + (i + .5) * pitch
                path = np.array([[x, *slope(s, side)] for s in ss])
                # 板瓦：凹槽，宽 0.22
                def prof_b(j, t): a = np.linspace(np.pi * .15, np.pi * .85, 7); return np.stack([np.cos(a) * .115, -np.sin(a) * .03 + .0], 1)[::-1] * [1, 1]
                k.sweep(path, prof_b, np.array(TILE) * (1 + rng.normal(0, .06)), 'tile', up=(-side * 0, -side, 0) if False else (0, 0, 1))
                # 筒瓦：凸，压在两行板瓦之间
                xc = x + pitch / 2
                if i < nrow - 1:
                    path2 = np.array([[xc, *slope(s, side)] for s in ss]) + [0, 0, .035]
                    def prof_t(j, t): a = np.linspace(0, np.pi, 9); return np.stack([np.cos(a) * .065, np.sin(a) * .05], 1)
                    k.sweep(path2, prof_t, np.array(TILE) * (.92 + rng.normal(0, .05)), 'tile')
                    # 瓦当：圆盘
                    ye, zE = slope(1.0, side); k.cyl((xc, ye, zE + .035), (xc, ye + side * .02, zE + .035), .065, 18, col=(66, 68, 70), kind='tile')
                # 滴水：板瓦檐口，雨从这里成串滴下
                ye, zE = slope(1.0, side)
                k.box((x, ye + side * .01, zE - .02), (.11, .012, .035), col=(68, 70, 72), kind='tile')
                self.drips.append(np.array([x, ye + side * .03, zE - .06]))
            # 檐下椽
            for x in np.arange(-W / 2 - over + .1, W / 2 + over, .22):
                a = np.array([x, side * (D / 2 - .2), slope((D / 2 - .2) / (D / 2 + ev), side)[1] - .1]); b = np.array([x, *slope(.98, side)]) + [0, 0, -.09]
                k.cyl(a, b, .045, 8, col=WOOD_D, kind='wood', caps=True)
        # 正脊、鸱尾
        k.box((0, 0, zr + .12), (half - .2, .14, .16), col=(64, 66, 68), kind='tile')
        k.box((0, 0, zr + .3), (half - .25, .1, .04), col=(58, 60, 62), kind='tile')
        from sdf import mesh, cone, union, ellipsoid, sub, rotm
        for s in (-1, 1):
            x0 = s * (half - .2); base = np.array([x0, 0, zr + .2])
            f = union(cone(base, base + [-s * .05, 0, .55], .17, .1), cone(base + [-s * .05, 0, .55], base + [-s * .3, 0, .72], .1, .04), k=.06)
            f = union(f, ellipsoid(base + [-s * .12, 0, .2], (.18, .09, .22)), k=.05)
            f = sub(f, ellipsoid(base + [-s * .2, 0, .5], (.1, .2, .14)), .03)
            v, F, N = mesh(f, base + [-.5, -.25, -.05], base + [.5, .25, .9], .012)
            k.add('tile', v, F, N, (60, 62, 64))
        # 两山的博风板
        for s in (-1, 1):
            path = np.array([[s * half, *slope(t, -1)] for t in np.linspace(1, 0, 20)] + [[s * half, *slope(t, 1)] for t in np.linspace(0, 1, 20)[1:]]) + [0, 0, .02]
            def prof_f(j, t): return np.array([[-.02, -.25], [.02, -.25], [.02, .05], [-.02, .05]])
            k.sweep(path, prof_f, WOOD_D, 'wood', up=(1, 0, 0), closed=True)
        # 檐下拱眼壁：墙顶到屋面之间封白灰；两山墙三角形山花
        for side in (-1, 1):
            y = side * D / 2; sw = (D / 2) / (D / 2 + ev); zt = slope(sw, side)[1] - .06
            for x0 in np.linspace(-W / 2, W / 2, 7)[:-1]:
                x1 = x0 + W / 6; z0 = pl + H - .24
                k.grid(lambda u, v, x0=x0, x1=x1, z0=z0, zt=zt, y=y: np.stack([x0 + u * (x1 - x0), np.full_like(u, y + side * .02), z0 + v * (zt - z0)], -1), 8, 6, PLASTER, 'plaster', name='拱眼壁')
        for s in (-1, 1):
            x = s * W / 2
            def gable(u, v, x=x):
                y = (u - .5) * D; sw = np.abs(y) / (D / 2 + ev); zt = zr - (zr - ze) * (1 - (1 - sw) ** 1.35) - .06; z0 = pl + H - .24
                return np.stack([np.full_like(u, x), y, z0 + v * (zt - z0)], -1)
            k.grid(gable, 30, 14, PLASTER, 'plaster', name='山花')
        self.zr, self.ze = zr, ze
