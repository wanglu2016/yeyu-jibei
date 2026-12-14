# 夜雨寄北 | 全片装配：两处场景、三个人、九个镜头、1440 帧的时间线。
# 输出 build/scene.bin（渲染器用）和 build/anim.npz（Blender 工程用：各骨骼逐帧四元数、道具与机位）。
# 用法：python film.py [frames=1440] [--quick]
import os, sys, os, json, time, numpy as np
from scipy.spatial.transform import Rotation as Ro
from scenefile import SceneOut
from person import Person, cached
from rig import axis_angle
import pose as po, props as pr, yard as st
import stage_bashan as sb, stage_xichuang as xc
from sdf import mesh

FPS = 24; N = 1440
SHOTS = [  # 名称, 起帧, 止帧, 场景
    ('S1 巴山远景', 0, 168, 'b'), ('S2 雨打芭蕉', 168, 336, 'b'), ('S3 秋池涨水', 336, 504, 'b'), ('S4 窗下写信', 504, 696, 'b'),
    ('S5 烛花', 696, 840, 'b'), ('S6 剪烛', 840, 1032, 'x'), ('S7 却话', 1032, 1224, 'x'), ('S8 西窗月', 1224, 1344, 'x'), ('S9 巴山夜雨', 1344, 1440, 'b')]
SUBS = [('君问归期未有期', 1.0, 6.6), ('巴山夜雨涨秋池', 15.0, 20.6), ('何当共剪西窗烛', 29.5, 35.8), ('却话巴山夜雨时', 44.5, 51.5)]
T_TRIM = 36.4   # 剪下烛花的时刻（秒）

def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def lerp(a, b, t): return np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * t
def noise1(t, seed=0, f=1.0):
    """一维平滑噪声：几个不可公约频率的正弦叠加。"""
    r = np.random.default_rng(seed); s = 0
    for k in range(5): s = s + np.sin(t * f * (1.3 + 1.7 * k + r.uniform(0, .5)) + r.uniform(0, 6.28)) / (k + 1)
    return s / 2.3

def shot_of(f):
    for i, (n, a, b, sc) in enumerate(SHOTS):
        if a <= f < b: return i
    return len(SHOTS) - 1

def look(pos, tgt, up=(0, 0, 1)): return np.asarray(pos, float), np.asarray(tgt, float) - np.asarray(pos, float)

def blend_pose(A, B, t):
    """两组局部旋转按 t 球面插值。"""
    out = {}
    for k in set(A) | set(B):
        Ra = A.get(k, np.eye(3)); Rb = B.get(k, np.eye(3))
        if t <= 0: out[k] = Ra; continue
        if t >= 1: out[k] = Rb; continue
        q = Ro.from_matrix([Ra, Rb]); from scipy.spatial.transform import Slerp
        out[k] = Slerp([0, 1], q)([t]).as_matrix()[0]
    return out

def compose(base, extra):
    out = dict(base)
    for k, R in extra.items(): out[k] = R @ out.get(k, np.eye(3))
    return out

def blink(t, seed):
    r = np.random.default_rng(seed); times = np.cumsum(r.uniform(2.2, 4.8, 40))
    d = np.min(np.abs(t - times)); return .55 * np.exp(-(d / .06) ** 2)

class Film:
    def __init__(self, frames=N, quick=False):
        t0 = time.time(); self.F = frames; self.quick = quick
        S = self.S = SceneOut(frames)
        self.B = sb.Bashan(S); print('bashan', round(time.time() - t0, 1), flush=True)
        self.X = xc.Xichuang(S); print('xichuang', round(time.time() - t0, 1), flush=True)
        self.poet = Person(dict(name='poet', age=50, skin=(194, 148, 118), robe=(178, 166, 144), collar=(150, 138, 118), belt=(52, 34, 24), seed=3))
        self.poet2 = Person(dict(name='poet2', age=50, skin=(194, 148, 118), robe=(160, 174, 186), collar=(128, 142, 156), belt=(52, 34, 24), seed=3))
        self.jun = Person(dict(name='jun', age=42, sex='neutral', slim=.7, skin=(200, 156, 128), robe=(112, 52, 44), collar=(90, 40, 34), belt=(40, 30, 26), seed=9, beard=False))
        print('people', round(time.time() - t0, 1), flush=True)
        self.times = np.arange(frames) / FPS
        self.anim = {}
        self.animate_people(); print('anim', round(time.time() - t0, 1), flush=True)
        self.props(); self.lights(); self.cameras(); self.environment()
        print('film built', round(time.time() - t0, 1), flush=True)

    # ------------------------------------------------ 人物动作
    def animate_people(self):
        S = self.S; F = self.F; T = self.times
        # 今夜：写字。腕在纸上走一列列字：每字约 0.9 秒，字内小幅折转，字间提笔
        P = self.poet; rig = P.rig
        base_loc, M0, g0 = po.pose_writing(P)
        mats = np.zeros((F, len(rig.names), 4, 4)); quats = np.zeros((F, len(rig.names), 4)); self.brush_M = np.zeros((F, 4, 4))
        for f in range(F):
            t = T[f]; loc = {}
            ch = t / .9; k = np.floor(ch); u = ch - k
            col = np.floor(k / 7); row = k % 7
            stroke = np.array([.006 * np.sin(u * 9 + k) + .004 * np.sin(u * 23), .011 * u + .003 * np.sin(u * 13), .004 * (1 - np.sin(np.pi * u)) + .008 * sm(.85, 1, u)])
            drift = np.array([-.03 * (col % 3), .025 * row - .07, 0])
            # S4 后半段停笔、抬头看烛
            pause = sm(25.3, 26.2, t) * (1 - sm(56.0, 56.8, t)) if t < 56 else 0.0
            look = sm(26.0, 27.2, t) * (1 - sm(56.0, 56.8, t)) if t < 56 else 0.0
            wrist = np.array([-.075, -.39, .468]) + (stroke + drift) * (1 - pause) + np.array([0, .03, .06]) * pause
            loc = {}
            loc['spine'] = axis_angle([1, 0, 0], .1 - .05 * look); loc['chest'] = axis_angle([1, 0, 0], .06 + .01 * np.sin(t * 1.6))
            loc['neck'] = axis_angle([1, 0, 0], .22 - .14 * look) @ axis_angle([0, 0, 1], .18 * look)
            loc['head'] = axis_angle([1, 0, 0], .26 - .22 * look) @ axis_angle([0, 0, 1], .06 + .28 * look) @ axis_angle([0, 1, 0], -.06 * look)
            fk = rig.fk
            po.arm_ik(P, 'R', loc, wrist, (-1, .3, -.4), fk)
            Mf = fk(loc); bf = rig.idx('fore.R')
            X = np.array([.45, -.55, -.7]); X /= np.linalg.norm(X); Z = np.array([-.6, .25, .35]); Z -= X * (Z @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
            po.hand_pose(P, 'R', loc, Mf[bf][:3, :3], np.stack([X, Y, Z], 1)); po.curl(P, 'R', loc, po.GRIPS['brush'], thumb=(.45, .35, .25))
            po.arm_ik(P, 'L', loc, (.17, -.36 + .01 * np.sin(t * .3), .375), (1, .2, -.5), fk)
            Mf = fk(loc); bf = rig.idx('fore.L')
            X = np.array([-.25, -.95, -.12]); X /= np.linalg.norm(X); Z = np.array([0, 0, 1.]); Z -= X * (Z @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
            po.hand_pose(P, 'L', loc, Mf[bf][:3, :3], np.stack([X, Y, Z], 1)); po.curl(P, 'L', loc, po.GRIPS['flat'], thumb=(.1, .05, 0))
            b = blink(t, 3); loc['lid.L'] = axis_angle([1, 0, 0], b); loc['lid.R'] = axis_angle([1, 0, 0], b)
            M = fk(loc); mats[f] = self.B.place @ M
            for i, n in enumerate(rig.names): quats[f, i] = Ro.from_matrix(loc.get(n, np.eye(3))).as_quat()
            def tip(fn): bb = rig.idx(f'{fn}3.R'); return M[bb][:3, :3] @ rig.tail[bb] + M[bb][:3, 3]
            g = (tip('thumb') + tip('index') + tip('middle')) / 3
            # 笔：竖直，穿过握点；笔尖离纸的高度随提笔
            Bm = np.eye(4); Bm[:3, 3] = (g[0], g[1], .33 + .0012 + max(0, wrist[2] - .468) * .9 + .0)
            hb = rig.idx('hand.R'); Rh = M[hb][:3, :3]; tilt = Rh @ np.array([0, 0, 1.])
            self.brush_M[f] = self.B.place @ Bm
        self.add_person(P, mats); self.anim['poet'] = (quats, rig)
        # 他日：君剪烛、收手、听；诗人看烛、说话
        X_ = self.X; J = self.jun; rj = J.rig; Pp = self.poet2; rp = Pp.rig
        inv = np.linalg.inv(X_.place_jun); wick_l = (inv @ np.r_[X_.flame_base, 1])[:3]
        trim_loc, _, _ = po.pose_trim(J, wick_l + [0, 0, -.004])
        rest_loc, _ = po.pose_seated(J, head=(.12, 0, 0))
        mj = np.zeros((F, len(rj.names), 4, 4)); qj = np.zeros((F, len(rj.names), 4)); self.sc_M = np.zeros((F, 4, 4)); self.sc_open = np.zeros(F)
        mp = np.zeros((F, len(rp.names), 4, 4)); qp = np.zeros((F, len(rp.names), 4))
        seat_p, _ = po.pose_seated(Pp, head=(.15, 0, .04)); talk_p, _ = po.pose_seated(Pp, head=(-.02, .0, -.05))
        for f in range(F):
            t = T[f]
            w = sm(37.0, 38.6, t)  # 收手
            loc = blend_pose(trim_loc, rest_loc, w)
            nod = .06 * np.sin(max(0, t - 44) * 2.3) * sm(44, 45, t) * (1 - sm(50, 51, t))
            loc = compose(loc, {'head': axis_angle([1, 0, 0], nod) @ axis_angle([0, 0, 1], .05 * np.sin(t * .4))})
            b = blink(t, 9); loc['lid.L'] = axis_angle([1, 0, 0], b); loc['lid.R'] = axis_angle([1, 0, 0], b)
            M = rj.fk(loc); mj[f] = X_.place_jun @ M
            for i, n in enumerate(rj.names): qj[f, i] = Ro.from_matrix(loc.get(n, np.eye(3))).as_quat()
            def tipj(fn): bb = rj.idx(f'{fn}3.R'); return M[bb][:3, :3] @ rj.tail[bb] + M[bb][:3, 3]
            g = X_.place_jun @ np.r_[(tipj('thumb') + tipj('index') + tipj('middle')) / 3, 1]
            hb = rj.idx('hand.R'); Rh = (X_.place_jun[:3, :3] @ M[hb][:3, :3])
            if t < 38.3:
                d = Rh @ np.array([1., 0, 0]); d = d - np.array([0, 0, d[2] * .7]); d /= np.linalg.norm(d); side = np.cross(d, [0, 0, 1]); side /= np.linalg.norm(side); up = np.cross(side, d)
                Ms = np.eye(4); Ms[:3, 0] = d; Ms[:3, 1] = side; Ms[:3, 2] = up; Ms[:3, 3] = g[:3] - d * .012
            else:
                Ms = np.eye(4); Ms[:3, :3] = np.array(xc.rz(.4))[:3, :3]; Ms[:3, 3] = X_.scissors_rest
            if 38.0 < t < 38.3: Ms[:3, 3] = lerp(Ms[:3, 3], X_.scissors_rest, sm(38.0, 38.3, t))
            self.sc_M[f] = Ms; self.sc_open[f] = 1 - sm(T_TRIM - .25, T_TRIM, t)
            # 诗人：先低头看剪烛，后抬头说话，右手抬起作势
            talk = sm(41.0, 42.0, t)
            lp = blend_pose(seat_p, talk_p, talk)
            gest = sm(44.5, 45.4, t) * (1 - sm(48.5, 49.6, t))
            if gest > 0:
                lp2 = dict(lp); po.arm_ik(Pp, 'R', lp2, lerp((-.13, -.25, .285), (-.12, -.33, .5), gest), (-1, .3, -.4), rp.fk)
                Mf = rp.fk(lp2); bf = rp.idx('fore.R'); Xh = np.array([.3, -.85, .45]); Xh /= np.linalg.norm(Xh); Zh = np.array([-.8, .1, .2]); Zh -= Xh * (Zh @ Xh); Zh /= np.linalg.norm(Zh)
                po.hand_pose(Pp, 'R', lp2, Mf[bf][:3, :3], np.stack([Xh, np.cross(Zh, Xh), Zh], 1)); po.curl(Pp, 'R', lp2, po.GRIPS['relax'])
                lp = blend_pose(lp, lp2, gest)
            speak = talk * (1 - sm(52, 53, t)) * np.clip(.5 + .5 * np.sin(t * 9.1) * np.sin(t * 3.3 + 1), 0, 1) * (.9 if 42 < t < 52 else 0)
            lp = compose(lp, {'jaw': axis_angle([1, 0, 0], .1 * speak), 'head': axis_angle([1, 0, 0], .03 * np.sin(t * 1.1) * talk)})
            b = blink(t, 4); lp['lid.L'] = axis_angle([1, 0, 0], b); lp['lid.R'] = axis_angle([1, 0, 0], b)
            M = rp.fk(lp); mp[f] = X_.place_poet @ M
            for i, n in enumerate(rp.names): qp[f, i] = Ro.from_matrix(lp.get(n, np.eye(3))).as_quat()
        self.add_person(J, mj); self.add_person(Pp, mp); self.anim['jun'] = (qj, rj); self.anim['poet2'] = (qp, rp)

    def add_person(self, P, mats):
        arm = self.S.armature(mats)
        for p in P.parts:
            m = self.S.mesh(p['p'], p['f'], p['n'], p['col'], p['kind'], aux=p['aux'], bones=p['bi'], weights=p['bw']); self.S.skinned(m, arm)

    # ------------------------------------------------ 道具
    def props(self):
        S = self.S; F = self.F
        for (v, f, n, c, k) in pr.brush():
            m = S.mesh(v, f, n, c, k); S.anim(m, self.brush_M)
        for state, op in (('open', .3), ('closed', 0.0)):
            v, f, n = cached(('scissors', 3, op), lambda op=op: mesh(pr.scissors_tang(op), (-.08, -.05, -.01), (.1, .05, .01), .0004))
            m = S.mesh(v, f, n, (74, 70, 66), 'iron')
            Ms = self.sc_M.copy()
            hide = (self.sc_open < .5) if state == 'open' else (self.sc_open >= .5)
            Ms[hide, 2, 3] -= 50
            S.anim(m, Ms)
        # 西窗的烛芯：剪前长而结烛花，剪后短
        X_ = self.X; tt = self.times
        (wv, wf, wn), _ = cached(('wick-long2', pr.V_), lambda: pr.wick(np.array([0, 0, 0.]), .02, .8, .0026))
        base = X_.flame_base - [0, 0, .013]
        for nm, (v, f, n), show in (('long', (wv, wf, wn), tt < T_TRIM),):
            m = S.mesh(v, f, n, (18, 14, 12), 'wick'); Ms = np.tile(np.eye(4), (F, 1, 1)); Ms[:, :3, 3] = base; Ms[~show, 2, 3] -= 50; S.anim(m, Ms)
        # 水面：按时间涨
        lvl = st.WATER0 + (st.WATER1 - st.WATER0) * sm(14.5, 20.5, tt)
        Wm = np.tile(np.eye(4), (F, 1, 1)); Wm[:, 2, 3] = lvl; S.anim(self.B.water_mesh, Wm); self.water = lvl

    # ------------------------------------------------ 光
    def lights(self):
        S = self.S; F = self.F; t = self.times; B = self.B; X_ = self.X
        sc = np.array([shot_of(f) for f in range(F)]); inB = np.array([SHOTS[i][3] == 'b' for i in sc]); inX = ~inB
        fl1 = 1 + .1 * noise1(t, 1, 6) + .05 * noise1(t, 2, 17)
        fb = B.flame_base
        L = np.zeros((F, 16)); L[:, :3] = fb + [0, 0, .016]; L[:, 3] = .007; L[:, 4:7] = np.outer(fl1 * .2 * inB, [1, .56, .24]); L[:, 8] = 0; S.light(0, L)
        fl = np.zeros((F, 16)); fl[:, :3] = fb + np.c_[.0012 * noise1(t, 3, 4), .0012 * noise1(t, 4, 5), np.zeros(F)]; fl[:, 3] = .037 * (1 + .06 * noise1(t, 5, 9)); fl[:, 4] = .0062
        fl[:, 5] = 3.6 * fl1 * inB; fl[:, 6] = .0025 * noise1(t, 6, 3); fl[:, 7] = .0025 * noise1(t, 7, 3.4); fl[:, 8] = .85; fl[:, 9] = 1; S.flame(fl)
        w = B.window; R = np.zeros((F, 16)); R[:, :3] = w['c'] + [0, -.012, 0]; R[:, 3:6] = w['u']; R[:, 6:9] = w['v']; R[:, 12] = 1; R[:, 13] = 1; R[:, 14] = .45 * inB; S.light(1, R)
        Lt = np.zeros((F, 16)); Lt[:, :3] = B.lantern_c + np.c_[.004 * noise1(t, 8, .7), .004 * noise1(t, 9, .6), np.zeros(F)]; Lt[:, 3] = .23
        Lt[:, 4:7] = np.outer((1 + .05 * noise1(t, 10, 5)) * .85 * inB, [1, .6, .28]); Lt[:, 8] = 2; S.light(0, Lt)
        # 西窗之烛：剪前暗而摇，剪时一暗，剪后亮而稳
        tr = T_TRIM; pre = t < tr
        bright = np.where(pre, .75 + .2 * noise1(t, 11, 8), .35 + .65 * sm(tr + .05, tr + .7, t)) * (1 + np.where(pre, 0, .03 * noise1(t, 12, 4)))
        fx = X_.flame_base
        L2 = np.zeros((F, 16)); L2[:, :3] = fx + [0, 0, .014]; L2[:, 3] = .006; L2[:, 4:7] = np.outer(bright * .34 * inX, [1, .62, .3]); L2[:, 8] = 3; S.light(0, L2)
        f2 = np.zeros((F, 16)); f2[:, :3] = fx + np.where(pre[:, None], [0, 0, .006], [0, 0, 0]); f2[:, 3] = np.where(pre, .042, .031 * (.6 + .4 * sm(tr, tr + .6, t)))
        f2[:, 4] = np.where(pre, .0064, .0058); f2[:, 5] = 4.6 * bright * inX; f2[:, 6] = np.where(pre, .003, .0008) * noise1(t, 13, 4); f2[:, 7] = np.where(pre, .003, .0008) * noise1(t, 14, 4.4)
        f2[:, 8] = np.where(pre, .8, 0); f2[:, 9] = np.where(pre, 1, 0); S.flame(f2)
        md = X_.moon_dir; Lm = np.zeros((F, 16)); Lm[:, :3] = md; Lm[:, 3] = .01; Lm[:, 4:7] = np.outer(inX * .3, [.55, .66, .95]); Lm[:, 8] = 4; Lm[:, 9:12] = xc.ORIGIN; Lm[:, 12] = 60; S.light(2, Lm)
        self.inB = inB

    # ------------------------------------------------ 机位
    def cameras(self):
        S = self.S; F = self.F; t = self.times; B = self.B; X_ = self.X; tc = X_.table_c; O = xc.ORIGIN
        fbB = B.flame_base; fbX = X_.flame_base; win = B.window['c']
        poet_head = (B.place @ np.r_[0, -.05, .9, 1])[:3]; hands = (B.place @ np.r_[0, -.42, .42, 1])[:3]
        def path(a, b, u, ease=True): return lerp(a, b, sm(0, 1, u) if ease else u)
        for f in range(F):
            tt = t[f]; i = shot_of(f); n, a, b, scn = SHOTS[i]; u = (f - a) / max(1, b - a - 1)
            ex = 2.2; fstop = 8; focal = 35
            if i == 0:
                k = u ** .75; pos = path((70, -360, 165), (10, -30, 7.5), k); tgt = path((0, 40, 40), (2.0, -2.2, 1.8), sm(0, 1, u)); focal = 32 + 8 * u; fstop = 11; ex = 2.7
            elif i == 1:
                pos = path((4.7, -6.35, 1.22), (4.35, -5.85, 1.34), u); tgt = (2.65, -3.1, 1.7); focal = 45; fstop = 4
                foc = lerp(np.linalg.norm(np.array([3.05, -3.55, 2.0]) - pos), np.linalg.norm(np.array([2.0, -2.2, 1.7]) - pos), sm(.55, .85, u)); ex = 2.6
            elif i == 2:
                pos = path((-2.5, -7.75, .42), (-2.25, -7.35, .34), u); tgt = path((-.6, -5.0, -.2), (-.55, -4.9, -.1), u); focal = 32; fstop = 5.6; ex = 3.0
            elif i == 3:
                pos = path((2.62, -.3, 1.08), (2.42, -.55, 1.02), u); tgt = path(poet_head - [0, 0, .2], poet_head - [0, 0, .1], u); focal = 40; fstop = 2.8; ex = 1.2
            elif i == 4:
                k = u ** 2.2; d0 = np.array([.33, .06, .03]); pos = fbB + [0, 0, .012] + d0 * (1 - k) * 1.0 + np.array([.015, .004, 0]) * k
                tgt = fbB + [0, 0, .012]; focal = 60 + 30 * u; fstop = 2.8; ex = 1.0 + 1.6 * sm(.85, 1, u)
            elif i == 5:
                k1 = sm(35.0, 35.7, tt); k2 = sm(37.6, 40.5, tt)
                near = fbX + [.24, .05, .025]
                # 剪完退到君的身后：君只见背影与手（留白）
                pos = lerp(lerp(fbX + [.03, .004, .01], near, k1), tc + [1.12, -1.7, 1.18], k2); tgt = lerp(fbX + [-.01, -.03, -.004], tc + [.02, .3, .48], k2)
                focal = 60 - 22 * k2; fstop = lerp(5.6, 4, k2); ex = lerp(-.6, 1.5, k2) + 1.6 * (1 - k1)
            elif i == 6:
                # 过君的肩看说话的人：君背对镜头，虚在前景
                if os.environ.get('YY_S7', 'A') == 'A' or (os.environ.get('YY_S7') == 'AB' and u < .5):
                    pos = lerp(tc + [1.12, -1.7, 1.18], tc + [.98, -1.5, 1.14], sm(0, 1, u)); tgt = lerp(tc + [.02, .3, .48], tc + [0, .36, .5], u)
                else:
                    pos = lerp(tc + [-1.05, -1.62, 1.2], tc + [-.92, -1.45, 1.16], sm(0, 1, u)); tgt = lerp(tc + [.05, .42, .5], tc + [.03, .46, .52], u)
                focal = 38; fstop = 4; ex = 1.5
            elif i == 7:
                wnd = np.array([X_.window['x'], X_.window['y'], (X_.window['z0'] + X_.window['z1']) / 2])
                # 接 S7 的过肩机位，从君的身后上方飞向西窗、出窗看月（不经过君的正面）
                pos = lerp(tc + [.98, -1.5, 1.14], wnd + [-.5, .05, .1], sm(0, 1, u)); t0_ = lerp(tc + [0, .36, .5], wnd + [0, 0, -.1], sm(0, .35, u))
                tgt = lerp(t0_, wnd + X_.moon_dir * 30, sm(.35, .9, u)); focal = 30 + 8 * (1 - sm(0, .3, u)); fstop = 8; ex = 1.6 + 1.0 * sm(.4, 1, u)
            else:
                pos = path((1.75, -4.7, 1.62), (1.25, -7.2, 2.05), u); tgt = (2.1, -2.2, 1.85); focal = 40; fstop = 5.6; ex = 2.4 - 6 * sm(.62, 1, u)
            pos = np.asarray(pos, float); tgt = np.asarray(tgt, float); d = tgt - pos
            if i == 5 and tt < 37.6: foc = np.linalg.norm(fbX - pos)
            # 手持感：极轻的漂移
            pos = pos + np.array([noise1(tt, 21, .7), noise1(tt, 22, .6), noise1(tt, 23, .8)]) * .004 * (i not in (0, 4))
            S.cam[f, :3] = pos; S.cam[f, 3:6] = d; S.cam[f, 6:9] = (0, 0, 1); S.cam[f, 9] = focal; S.cam[f, 10] = 36
            S.cam[f, 11] = foc if i in (1,) or (i == 5 and tt < 37.6) else np.linalg.norm(d) * (1 if i not in (2,) else .8); S.cam[f, 12] = fstop; S.cam[f, 13] = i; S.env[f, 19] = ex

    def environment(self):
        S = self.S; F = self.F; t = self.times; inB = self.inB
        E = S.env
        E[:, 0] = .85 * inB; E[:, 1] = 7.0; E[:, 2] = .5 + .3 * noise1(t, 31, .2); E[:, 3] = .2
        E[:, 4:7] = np.where(inB[:, None], [.016, .02, .03], [.006, .009, .018]); E[:, 16:19] = np.where(inB[:, None], [.024, .028, .036], [.012, .016, .026])
        E[:, 7] = (~inB).astype(float)
        E[:, 8:11] = np.where(inB[:, None], [.022, .026, .033], [.004, .005, .008]); E[:, 11] = np.where(inB, .0025, .0008); E[:, 26] = 40
        E[:, 12] = t; E[:, 13] = inB * 1.0; E[:, 14] = 1.0; E[:, 15] = .3
        # S1 远景：雨雾比天更亮一些，近山压成深色剪影，一层层往远处淡下去（雨里的山如水墨）
        a1 = SHOTS[0][2]; g = float(os.environ.get('YY_S1FOG', '2.4')); k = np.where(np.arange(F) < a1, 1 + (g - 1) * (1 - sm(.6, 1, np.arange(F) / a1)), 1.0)[:, None]
        E[:, 8:11] *= k; E[:, 16:19] *= np.sqrt(k)
        E[:, 20:23] = self.X.moon_dir; E[:, 23] = 1.0; E[:, 25] = .6

    def write(self, out):
        os.makedirs(os.path.dirname(out), exist_ok=True); self.S.write(out)
        A = {}
        for k, (q, rig) in self.anim.items():
            A[k + '_q'] = q.astype('f4'); A[k + '_names'] = np.array(rig.names); A[k + '_head'] = np.array(rig.head); A[k + '_tail'] = np.array(rig.tail); A[k + '_parent'] = np.array(rig.parent)
        np.savez_compressed(out.replace('.bin', '_anim.npz'), cam=self.S.cam, env=self.S.env, brush=self.brush_M, scissors=self.sc_M, sc_open=self.sc_open, water=self.water,
                            place_poet=self.B.place, place_poet2=self.X.place_poet, place_jun=self.X.place_jun, **A)
        json.dump(dict(fps=FPS, frames=self.F, shots=SHOTS, subs=SUBS, trim=T_TRIM), open(out.replace('.bin', '_shots.json'), 'w'), ensure_ascii=False, indent=1)

if __name__ == '__main__':
    fr = int(sys.argv[1]) if len(sys.argv) > 1 else N
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'build', 'scene.bin')
    Film(fr).write(out); print('written', out)
