# 夜雨寄北 | 人物：跪坐的人，头、手、身、袍、幞头、眼、须，均由距离场取面，再按骨骼算蒙皮权重。
# 局部坐标：人物正面朝 -Y，Z 向上，原点在臀下地面（坐垫面）。单位米。
import numpy as np
from sdf import *

# ---------------------------------------------------------------- 头
def head_sdf(p):
    """p: 参数字典（脸型差异）。头局部坐标：下巴底 z=0，正面 -Y。"""
    w = p.get('w', 1.0); jaw = p.get('jaw', 1.0); nose = p.get('nose', 1.0); lip = p.get('lip', 1.0)
    cran = ellipsoid((0, .012, .135), (.073 * w, .096, .098))
    fore = ellipsoid((0, -.058, .142), (.06 * w, .034, .046))
    brow = union(cone((.011, -.0885, .134), (.05 * w, -.077, .136), .0085, .0075),
                 cone((-.011, -.0885, .134), (-.05 * w, -.077, .136), .0085, .0075), k=.006)
    mid = ellipsoid((0, -.052, .088), (.057 * w, .046, .056))
    zyg = union(ellipsoid((.048 * w, -.06, .101), (.018, .016, .013), rotm(0, 0, -.5)),
                ellipsoid((-.048 * w, -.06, .101), (.018, .016, .013), rotm(0, 0, .5)))
    jawL = cone((.062 * w, .012, .075), (.02 * jaw, -.074, .014), .017, .015)
    jawR = cone((-.062 * w, .012, .075), (-.02 * jaw, -.074, .014), .017, .015)
    chin = ellipsoid((0, -.0835, .017), (.0225 * jaw, .016, .019))
    low = ellipsoid((0, -.048, .04), (.045 * w, .043, .043))
    neck = cone((0, .03, -.1), (0, .012, .07), .055, .049)
    nape = ellipsoid((0, .055, .06), (.05, .04, .06))
    face = union(cran, fore, mid, low, chin, jawL, jawR, k=.022)
    face = union(face, zyg, k=.016)
    face = union(face, brow, k=.012)
    face = union(face, neck, nape, k=.03)
    # 鼻
    n = nose
    bridge = cone((0, -.0935, .124), (0, -.1165 * n, .08), .0068, .0084)
    tip = sphere((0, -.1145 * n, .0735), .0108)
    alae = union(sphere((.0135, -.1005, .0675), .0083), sphere((-.0135, -.1005, .0675), .0083))
    col = cone((0, -.104, .064), (0, -.098, .060), .004, .0035)
    nosem = union(bridge, tip, alae, col, k=.006)
    face = union(face, nosem, k=.007)
    nostr = union(ellipsoid((.0072, -.1045, .0625), (.0034, .0052, .0026), rotm(0, 0, .35)),
                  ellipsoid((-.0072, -.1045, .0625), (.0034, .0052, .0026), rotm(0, 0, -.35)))
    face = sub(face, nostr, .0018)
    # 唇与口
    up = ellipsoid((0, -.0905, .0495), (.0245 * lip, .0105, .0078))
    lo_ = ellipsoid((0, -.0875, .0395), (.0215 * lip, .0108, .0074))
    face = union(face, up, lo_, k=.005)
    philtrum = cone((0, -.1005, .061), (0, -.0995, .0535), .0016, .0016)
    face = sub(face, philtrum, .0035)
    slit = union(cone((-.0255 * lip, -.0855, .0435), (-.008, -.0955, .0448), .0011, .0012),
                 cone((-.008, -.0955, .0448), (.008, -.0955, .0448), .0012, .0012),
                 cone((.008, -.0955, .0448), (.0255 * lip, -.0855, .0435), .0012, .0011))
    face = sub(face, slit, .0012)
    corners = union(sphere((.0262 * lip, -.0855, .0438), .0028), sphere((-.0262 * lip, -.0855, .0438), .0028))
    face = sub(face, corners, .003)
    # 法令纹、下眼睑下的浅沟
    nl = union(cone((.019, -.097, .066), (.029 * lip, -.083, .041), .0018, .0012),
               cone((-.019, -.097, .066), (-.029 * lip, -.083, .041), .0018, .0012))
    face = sub(face, nl, .004)
    # 眼睑：眼球外包一层壳，正面切出杏仁形眼裂；眉下凹进一点形成上睑沟
    E = [(s * .0315 * w, -.0745, .1165) for s in (1, -1)]
    lids = union(sphere(E[0], .0133), sphere(E[1], .0133))
    face = union(face, lids, k=.0042)
    sulc = union(ellipsoid((E[0][0] + .002, -.0905, .1265), (.015, .006, .0048)), ellipsoid((E[1][0] - .002, -.0905, .1265), (.015, .006, .0048)))
    face = sub(face, sulc, .006)
    tear = union(sphere((E[0][0] - .016, -.087, .1145), .004), sphere((E[1][0] + .016, -.087, .1145), .004))
    face = sub(face, tear, .004)
    def almond(c, s):
        # 两个沿 Y 的圆柱相交：宽约 28 mm、高约 10.5 mm；外眼角上挑约 6 度
        R, off = .02145, .01625; ang = s * .1; ca, sa = np.cos(ang), np.sin(ang)
        cx, cz = c[0], c[2] + .0004
        def f(P):
            x = P[:, 0] - cx; z = P[:, 2] - cz
            xr = ca * x - sa * z * s * 0 + 0 * z; zr = z - s * np.tan(ang) * x * s
            a = np.sqrt(xr ** 2 + (zr - off - .0006) ** 2) - R
            b = np.sqrt(xr ** 2 + (zr + off) ** 2) - R
            slab = P[:, 1] - (c[1] - .0025)
            return np.maximum(np.maximum(a, b), slab)
        return f
    openings = union(almond(E[0], 1), almond(E[1], -1))
    face = sub(face, openings, .0009)
    # 耳
    def ear(s):
        c = (s * .0745 * w, .014, .1)
        R = rotm(0, 0, 0) @ rotm(-.25, 0, 0) @ rotm(0, 0, s * .25)
        outer = ellipsoid(c, (.0075, .0205, .031), R)
        bowl = ellipsoid((c[0] + s * .0062, c[1] - .002, c[2] + .002), (.0058, .0135, .021), R)
        lobe = ellipsoid((c[0] + s * .001, c[1] - .004, c[2] - .026), (.0055, .009, .009))
        return sub(union(outer, lobe, k=.004), bowl, .002)
    face = union(face, ear(1), ear(-1), k=.004)
    # 极细的皮肤起伏
    face = displace(face, lambda P: .00022 * fbm(P, .012, 3, 5))
    return face, E

def head_colors(v, p, E):
    """肤色：底色、颊与鼻尖偏红、唇、须根青、眼眶微暗。返回 sRGB 0–255。"""
    base = np.array(p.get('skin', (198, 150, 118)), float)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    c = np.tile(base, (len(v), 1))
    def blob(cx, cy, cz, r):
        return np.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (r * r))
    red = np.array([18, -14, -16.])
    cheek = blob(.042, -.07, .085, .025) + blob(-.042, -.07, .085, .025)
    c += red[None] * (cheek * .45 + blob(0, -.112, .072, .012) * 1.1 + blob(.075, .012, .1, .02) * .8 + blob(-.075, .012, .1, .02) * .8)[:, None]
    lipm = np.clip(1 - np.abs(z - .044) / .0125, 0, 1) * np.clip(1 - np.abs(x) / .027, 0, 1) * (y < -.08)
    c = c * (1 - lipm[:, None] * .5) + np.array([166, 92, 84.])[None] * lipm[:, None] * .5
    # 须根：下巴、上唇、腮
    stub = (np.clip((.06 - z) / .03, 0, 1) * np.clip((-y - .03) / .03, 0, 1) * (np.abs(x) < .06)
            + np.clip(1 - np.abs(z - .057) / .006, 0, 1) * (np.abs(x) < .024) * (y < -.09)) * p.get('stubble', .18)
    stub = np.clip(stub, 0, 1)
    c = c * (1 - stub[:, None] * .22) + np.array([92, 88, 84.])[None] * stub[:, None] * .22
    # 眼眶
    for e in E:
        ring = blob(e[0], e[1] - .008, e[2], .018)
        c -= np.array([14, 16, 10.])[None] * ring[:, None] * .7
    # 鬓发：幞头边缘之下、耳前的一窄条，颈后发际
    tb = (np.abs(x) > .063) & (y > -.035) & (y < .012) & (z > .1) & (z < .15)
    nape = (y > .06) & (z > .045) & (z < .1)
    hairw = np.clip(((np.abs(x) - .063) / .006), 0, 1) * tb + np.clip((y - .06) / .01, 0, 1) * np.clip((z - .045) / .01, 0, 1) * nape
    hairw = np.clip(hairw, 0, 1)
    c = c * (1 - hairw[:, None]) + np.array([24, 20, 18.])[None] * hairw[:, None]
    hair = hairw > .5
    return np.clip(c, 0, 255), hair

# ---------------------------------------------------------------- 手
def hand_sdf(s=1.0, curl=.25, spread=1.0, thumb_in=0.0):
    """右手：腕在原点，掌心朝 -Z，手指沿 +X，拇指在 +Y 侧。s 缩放，curl 自然弯曲程度（只决定静止姿态）。"""
    def S(v): return tuple(np.array(v) * s)
    palm = box(S((.05, 0, 0)), S((.047, .04, .0125)), rad=.011 * s)
    palm = union(palm, ellipsoid(S((.03, .028, -.006)), S((.036, .022, .015))), k=.012 * s)  # 大鱼际
    palm = union(palm, ellipsoid(S((.045, -.03, -.004)), S((.04, .013, .012))), k=.01 * s)
    wrist = ellipsoid(S((-.03, 0, .002)), S((.05, .029, .019)))
    h = union(palm, wrist, k=.02 * s)
    fingers = {'index': ((.098, .027, .002), (.043, .025, .02), .0093),
               'middle': ((.101, .008, .003), (.047, .029, .021), .0095),
               'ring': ((.098, -.011, .002), (.044, .027, .021), .009),
               'pinky': ((.091, -.028, .0), (.034, .019, .018), .0078)}
    joints = {}
    for name, (base, L, r) in fingers.items():
        b = np.array(base) * s; b[1] *= spread
        dirs = {'index': .06, 'middle': .0, 'ring': -.06, 'pinky': -.13}[name] * spread
        ang = 0.0; pts = [b]
        for i, l in enumerate(L):
            ang += curl * (.35 + .25 * i)
            d = np.array([np.cos(ang) * np.cos(dirs), np.sin(dirs), -np.sin(ang)])
            pts.append(pts[-1] + d * l * s)
        rs = [r * s, r * .94 * s, r * .86 * s, r * .8 * s]
        fs = []
        for i in range(3):
            fs.append(cone(pts[i], pts[i + 1], rs[i], rs[i + 1]))
            if i: fs.append(sphere(pts[i] + np.array([0, 0, .002 * s]), rs[i] * 1.06))  # 指节
        tipn = pts[3] + (pts[3] - pts[2]) / np.linalg.norm(pts[3] - pts[2]) * -.002 * s
        fs.append(ellipsoid(pts[3] - (pts[3] - pts[2]) * .1, (rs[3] * 1.05, rs[3] * 1.0, rs[3] * .95)))
        h = union(h, union(*fs, k=.004 * s), k=.011 * s)
        h = union(h, sphere(b + np.array([-.004, 0, .006]) * s, r * 1.05 * s), k=.008 * s)  # 掌指关节
        joints[name] = pts
    # 拇指
    t0 = np.array([.018, .028, -.006]) * s
    ti = thumb_in
    t1 = np.array([.058, .056 - .015 * ti, -.014 - .01 * ti]) * s
    t2 = t1 + np.array([.03, .012 - .012 * ti, -.005 - .012 * ti]) * s
    t3 = t2 + np.array([.022, .004 - .008 * ti, -.003 - .01 * ti]) * s
    th = union(cone(t0, t1, .015 * s, .0115 * s), cone(t1, t2, .0112 * s, .0102 * s), cone(t2, t3, .0102 * s, .0088 * s), k=.005 * s)
    h = union(h, th, k=.014 * s)
    joints['thumb'] = [t0, t1, t2, t3]
    h = displace(h, lambda P: .0002 * fbm(P, .008, 3, 9))
    return h, joints

def hand_colors(v, joints, s, skin):
    c = np.tile(np.array(skin, float), (len(v), 1))
    # 指甲：指尖背面
    for name, pts in joints.items():
        tip = pts[-1]; d = pts[-1] - pts[-2]; d = d / np.linalg.norm(d)
        q = v - (tip - d * .006 * s)
        along = q @ d; up = v[:, 2] - tip[2]
        nail = (np.abs(along) < .007 * s) & (np.linalg.norm(q - np.outer(along, d), axis=1) < .009 * s) & (up > .002 * s)
        c[nail] = c[nail] * .55 + np.array([222, 190, 175.]) * .45
        # 指节处略暗（皱）
        for j in (1, 2):
            k = np.exp(-((v - pts[j]) ** 2).sum(1) / (.006 * s) ** 2) * (v[:, 2] > pts[j][2])
            c -= np.outer(k, [16, 18, 14])
    # 掌心偏粉
    palmside = np.clip((-v[:, 2] - .004 * s) / (.01 * s), 0, 1) * (v[:, 0] > 0)
    c += np.outer(palmside, [10, -4, -2])
    return np.clip(c, 0, 255)

# ---------------------------------------------------------------- 身体与袍（跪坐静止姿态）
# 关键点（人物局部，朝 -Y），按 1.68 米成年男子跪坐、臀坐在脚跟上。
def landmarks(s=1.0):
    L = dict(
        pelvis=(0, .06, .25), hipR=(-.09, .0, .225), hipL=(.09, .0, .225),
        kneeR=(-.11, -.39, .065), kneeL=(.11, -.39, .065), ankleR=(-.085, .09, .05), ankleL=(.085, .09, .05),
        lumbar=(0, .07, .36), chest=(0, .065, .56), neck=(0, .052, .775), head=(0, .01, .86),
        shR=(-.172, .06, .755), shL=(.172, .06, .755), elR=(-.215, -.03, .51), elL=(.215, -.03, .51),
        wrR=(-.15, -.265, .445), wrL=(.15, -.265, .445))
    return {k: np.array(v) * s for k, v in L.items()}

def torus_xy(c, R, r, sx=1.0, sy=1.0, tilt=0.0):
    c = A(c); Rm = rotm(tilt, 0, 0).T
    def f(P):
        q = (P - c) @ Rm.T; q = q / A([sx, sy, 1])
        d = np.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2) - R
        return np.sqrt(d * d + q[:, 2] ** 2) * min(sx, sy) - r
    return f

def robe_sdf(L, p):
    """圆领袍（跪坐）。返回 (外袍距离场, 袖口内腔, 腰带, 领)。"""
    chest = ellipsoid(L['chest'] + [0, .008, .02], (.152, .106, .165))
    belly = ellipsoid(L['lumbar'] + [0, -.004, .07], (.148, .114, .125))
    hips = ellipsoid(L['pelvis'] + [0, .015, -.02], (.175, .145, .1))
    shoulders = union(cone(L['neck'] + [0, 0, -.025], L['shR'] + [0, 0, -.012], .058, .052), cone(L['neck'] + [0, 0, -.025], L['shL'] + [0, 0, -.012], .058, .052), k=.03)
    neck = cone(L['neck'] + [0, 0, -.05], L['neck'] + [0, -.006, .02], .066, .058)
    torso = union(chest, belly, hips, shoulders, neck, k=.055)
    # 大腿上的袍从胯斜到膝，膝前垂到地面；两膝之间布面相连
    thR = cone(L['hipR'] + [0, .02, .0], L['kneeR'] + [0, 0, .015], .088, .066); thL = cone(L['hipL'] + [0, .02, .0], L['kneeL'] + [0, 0, .015], .088, .066)
    shR = cone(L['kneeR'] + [0, .0, -.008], L['ankleR'] + [0, 0, .005], .06, .058); shL = cone(L['kneeL'] + [0, .0, -.008], L['ankleL'] + [0, 0, .005], .06, .058)
    bridge = box((0, -.2, .13), (.09, .17, .045), rotm(-.38, 0, 0), rad=.04)
    lower = union(thR, thL, shR, shL, bridge, k=.05)
    drape = ellipsoid((0, -.17, .0), (.27, .33, .022))
    lower = union(lower, drape, k=.06)
    body = union(torso, lower, k=.07)
    # 袖：上臂到腕，腕口略放宽，袖底垂一片
    def sleeve(sh, el, wr, side):
        up = cone(sh, el, .052 if p.get('nofolds') else .056, .058 if p.get('nofolds') else .062); fo = cone(el, wr + (wr - el) * .08, .06 if p.get('nofolds') else .064, .068 if p.get('nofolds') else .074)
        hang = cone(el + [0, -.01, -.045], wr + [0, .005, -.06], .042, .036)
        return union(up, fo, hang, k=.03)
    sR = sleeve(L['shR'], L['elR'], L['wrR'], -1); sL = sleeve(L['shL'], L['elL'], L['wrL'], 1)
    robe = union(body, sR, sL, k=.014)
    # 袖口掏空，让手腕从袖中伸出（布料模拟时 p['loose'] 把整件放松一圈）
    if p.get('loose'): robe = offset(robe, p['loose'])
    def cuff(el, wr):
        d = (wr - el) / np.linalg.norm(wr - el)
        return cone(wr - d * .07, wr + d * .2, .05, .056)
    holes = union(cuff(L['elR'], L['wrR']), cuff(L['elL'], L['wrL']))
    robe = sub(robe, holes, .006)
    robe = inter(robe, lambda P: -P[:, 2] + .0015, 0)  # 不低于地面
    if p.get('nofolds'):
        robe = inter(robe, lambda P: -P[:, 2] + .0015, 0)
        return robe, None, None, None
    # 衣褶：少而大的褶。先把褶线投到袍面上，再用「中间隆起、两侧凹下」的截面沿线推拉。
    base = robe
    rng = np.random.default_rng(p.get('seed', 7))
    def project(q, d, lo=-.02, hi=.25):
        q = A(q); d = A(d) / np.linalg.norm(d)
        a, b = lo, hi  # 沿 d 方向找 base=0
        fa = base((q + d * a)[None])[0]
        for _ in range(28):
            m = (a + b) / 2; fm = base((q + d * m)[None])[0]
            if (fm > 0) == (fa > 0): a, fa = m, fm
            else: b = m
        return q + d * ((a + b) / 2)
    curves = []  # (点列, 振幅, 宽度)
    # 胸前：从肩线垂到腰带的几道长褶（不和横褶交叉）
    zb = L['lumbar'][2] + .095
    for x0, amp in ((-.085, .0035), (-.03, .0028), (.04, .003), (.095, .0035)):
        x0 = x0 + rng.normal(0, .008)
        pts = [project((x0 + (z - .7) * .08 * np.sign(x0), .1, z), (0, -1, 0), 0, .3) for z in np.linspace(.71, zb + .035, 6)]
        curves.append((pts, amp, rng.uniform(.016, .022)))
    # 背后竖褶
    for x0 in (-.09, -.02, .07):
        pts = [project((x0 + rng.normal(0, .01), .0, z), (0, 1, 0), 0, .3) for z in np.linspace(.72, zb + .03, 5)]
        curves.append((pts, rng.uniform(.003, .0045), rng.uniform(.016, .024)))
    # 腰带勒出的短褶：在带上下各一小段，放射状
    for a0 in np.linspace(-2.6, 2.6, 16) + rng.normal(0, .06, 16):
        dirn = (np.sin(a0), -np.cos(a0) * .85, 0)
        for dz, ln in ((.012, .05), (-.012, -.06)):
            pts = [project((0, L['lumbar'][1], zb + dz + t * ln), dirn, 0, .3) for t in np.linspace(0, 1, 4)]
            curves.append((pts, .0032, .007))
    # 膝上放射褶：膝头到胯、膝头到地
    for side in ('R', 'L'):
        kn = L['knee' + side]; hp = L['hip' + side]
        for k in range(5):
            t = rng.uniform(.2, .95); a = (rng.uniform(-.6, .6))
            q0 = kn + [0, .03, .07]; q1 = hp + [np.sign(kn[0]) * a * .08, -.02, .12]
            pts = [project(q0 + (q1 - q0) * u + [0, 0, .25], (0, 0, -1), 0, .4) for u in np.linspace(.05, t, 5)]
            curves.append((pts, rng.uniform(.004, .007), rng.uniform(.014, .024)))
        for k in range(4):
            a = rng.uniform(-1.0, 1.0)
            pts = [project(kn + [np.sign(kn[0]) * a * .08 * u, -.05 - .1 * u, .2], (0, 0, -1), 0, .4) for u in np.linspace(0, 1, 5)]
            curves.append((pts, rng.uniform(.004, .007), rng.uniform(.012, .02)))
    # 地上的袍裾：向外的放射褶
    for k in range(10):
        a = rng.uniform(-2.6, 2.6); c0 = np.array([0, -.2, .0])
        pts = [project(c0 + [np.sin(a) * r, -np.cos(a) * r * 1.1, .2], (0, 0, -1), 0, .4) for r in np.linspace(.2, .32, 4)]
        curves.append((pts, rng.uniform(.003, .005), rng.uniform(.01, .016)))
    # 袖：上臂外侧两道顺臂长褶；肘弯（朝上的一侧）几道斜向的月牙褶；前臂下方垂坠的长褶；腕口上方两道不完整的环
    for side in ('R', 'L'):
        sh, el, wr = L['sh' + side], L['el' + side], L['wr' + side]; sx = np.sign(sh[0])
        def frame(axis):
            axis = axis / np.linalg.norm(axis); e1 = np.cross(axis, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
            if e2[2] > 0: e2 = -e2
            return axis, e1, e2   # e2 朝下
        def onsleeve(c, axis, th):
            a_, e1, e2 = frame(axis); return project(c, e1 * np.cos(th) + e2 * np.sin(th), 0, .2)
        ua = el - sh; fa = wr - el
        out = -1 if side == 'R' else 1  # e1 指向 -X：右臂外侧 th≈0，左臂外侧 th≈π
        th_out = 0.0 if side == 'R' else np.pi
        for k in range(1):
            th = th_out + rng.uniform(-.3, .3)
            pts = [onsleeve(sh + ua * u, ua, th + .15 * u) for u in np.linspace(.25, .85, 5)]
            curves.append((pts, .0028, .018))
        for k in range(5):  # 肘弯月牙褶：在前臂上侧（th≈-π/2），斜着跨过
            u0 = .03 + k * .055 + rng.uniform(0, .02); tilt = rng.uniform(.04, .09) * (1 if k % 2 else -1)
            pts = [onsleeve(el + fa * (u0 + tilt * (th + np.pi / 2)), fa, th) for th in np.linspace(-np.pi / 2 - .9, -np.pi / 2 + .9, 6)]
            curves.append((pts, rng.uniform(.004, .006) * (1 - k * .12), rng.uniform(.009, .012)))
        for k in range(3):  # 前臂下方垂坠的长褶
            th = np.pi / 2 + rng.uniform(-.7, .7)
            pts = [onsleeve(el + fa * u, fa, th) for u in np.linspace(.1, .9, 6)]
            curves.append((pts, rng.uniform(.0035, .005), rng.uniform(.014, .02)))
        for u in (.8, .9):  # 腕口上方的两道不完整的环
            a0 = rng.uniform(-np.pi, np.pi)
            pts = [onsleeve(el + fa * (u + .02 * np.sin(th * 2)), fa, th) for th in np.linspace(a0, a0 + 3.6, 9)]
            curves.append((pts, .0028, .008))
    CV = []
    for pts, amp, w in curves:
        pts = np.array(pts, float); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
        CV.append((pts, cum / max(cum[-1], 1e-9), amp, w, pts.min(0) - 3 * w, pts.max(0) + 3 * w))
    def folds(P):
        v = np.zeros(len(P))
        for pts, cum, amp, w, lo, hi in CV:
            m = np.all((P > lo) & (P < hi), 1)
            if not m.any(): continue
            Q = P[m]; best = np.full(len(Q), 1e9); tb = np.zeros(len(Q))
            for i in range(len(pts) - 1):
                a_, b_ = pts[i], pts[i + 1]; ab = b_ - a_; t = np.clip(((Q - a_) @ ab) / max(ab @ ab, 1e-12), 0, 1)
                r = np.linalg.norm(Q - (a_ + t[:, None] * ab), axis=1); better = r < best
                best = np.where(better, r, best); tb = np.where(better, cum[i] + t * (cum[i + 1] - cum[i]), tb)
            s2 = (best / w) ** 2; taper = np.sin(np.pi * np.clip(tb, 0, 1)) ** .6
            v[m] += -amp * taper * (1 - s2) * np.exp(-s2 / 2)
        zb_ = L['lumbar'][2] + .095; rr = np.hypot(P[:, 0], (P[:, 1] - L['lumbar'][1]) / .82)
        v += -.007 * np.exp(-((P[:, 2] - zb_ - .028) / .018) ** 2) * (rr < .24) + .004 * np.exp(-((P[:, 2] - zb_) / .01) ** 2) * (rr < .24)
        return v
    robe = displace(robe, folds)
    # 圆领袍右衽：领右侧向右腋下的一道叠边
    def placket(P):
        a = L['neck'] + [-.055, -.06, -.025]; b = L['shR'] + [.035, -.085, -.12]
        ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1); q = a + t[:, None] * ab
        d = np.linalg.norm((P - q)[:, :2], axis=1); return -.0028 * np.exp(-(d / .006) ** 2) * (np.abs(P[:, 2] - q[:, 2]) < .03)
    robe = displace(robe, placket)
    # 圆领：贴颈立起的一圈领边（高约 3.5 厘米、厚 7 毫米），前低后高；里面露一线白色中单领
    nc = L['neck'] + [0, -.004, .012]; Rt = rotm(-.28, 0, 0)
    def band(r, half_h, t, dz=0.0):
        def f(P):
            q = (P - nc - [0, 0, dz]) @ Rt; rr = np.sqrt((q[:, 0] / 1.0) ** 2 + (q[:, 1] / 1.12) ** 2)
            d1 = np.abs(rr - r) - t; d2 = np.abs(q[:, 2]) - half_h
            return np.minimum(np.maximum(d1, d2), 0) + np.sqrt(np.maximum(d1, 0) ** 2 + np.maximum(d2, 0) ** 2) - .002
        return f
    collar = band(.0595, .018, .0075)
    inner = band(.0525, .013, .0016, .006)
    belt = torus_xy(L['lumbar'] + [0, -.004, .095], .153, .0068, 1.0, .82, tilt=.05)
    # 带銙：前面一排方形小牌
    for k in range(-4, 5):
        ang = k * .22; cx = np.sin(ang) * .157; cy = L['lumbar'][1] - .004 - np.cos(ang) * .157 * .82
        belt = union(belt, box((cx, cy - .003, L['lumbar'][2] + .095), (.009, .003, .01), rotm(0, 0, -ang), rad=.0015))
    return robe, collar, inner, belt

# ---------------------------------------------------------------- 幞头
def futou_sdf(p):
    """头局部坐标。软裹幞头：包住颅顶，顶上隆起的巾子，边缘在额上约 4 厘米、耳上、颈后。"""
    cran = ellipsoid((0, .012, .135), (.073 * p.get('w', 1) + .0045, .096 + .0045, .098 + .0045))
    crown = ellipsoid((0, .018, .228), (.046, .056, .052))
    lobe = sub(crown, ellipsoid((0, .018, .292), (.012, .07, .03)), .015)
    cap = union(cran, lobe, k=.02)
    def edge(P):
        y = P[:, 1]; zb = .163 - .2 * (y + .09) - .6 * np.maximum(0, y)
        return zb - P[:, 2]
    cap = inter(cap, edge, .003)
    knot = ellipsoid((0, .105, .135), (.03, .016, .02))
    cap = union(cap, knot, k=.01)
    cap = displace(cap, lambda P: fbm(P * A([1, 1, .5]), .02, 2, 77) * .0012 + fbm(P, .004, 2, 7) * .0002)
    return cap

def ribbon(points, width, thick, up_hint=(0, -1, 0)):
    """带状网格（幞头的两脚）：沿点列的薄片，返回 p, f, n。"""
    pts = np.asarray(points, float); n = len(pts); P = []; N = []
    for i in range(n):
        t = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]; t /= np.linalg.norm(t)
        side = np.cross(t, up_hint); side /= np.linalg.norm(side); nrm = np.cross(side, t)
        w = width * (1 - .25 * i / (n - 1))
        for a in (-1, 1):
            for b in (-1, 1):
                P.append(pts[i] + side * (a * w / 2) + nrm * (b * thick / 2)); N.append(nrm * b + side * a * .2)
    F = []
    for i in range(n - 1):
        o = i * 4; q = o + 4
        for a, b in ((0, 1), (1, 3), (3, 2), (2, 0)):
            F += [(o + a, q + a, o + b), (o + b, q + a, q + b)]
    F += [(0, 1, 3), (0, 3, 2)]
    return np.array(P, 'f4'), np.array(F, 'i4'), np.array(N, 'f4') / np.linalg.norm(np.array(N), axis=1, keepdims=True)

# ---------------------------------------------------------------- 须、眉（发丝）
def strands(roots, dirs, lengths, radius, rng, curl=0.0, segs=6, sides=4, gravity=.3):
    """roots/dirs: (N,3)。每根是细锥管。返回 p,f,n。"""
    P = []; F = []; NN = []
    for r0, d0, L in zip(roots, dirs, lengths):
        d = np.array(d0, float); d /= np.linalg.norm(d); pts = [np.array(r0, float)]
        bend = rng.normal(0, curl, 3)
        for k in range(segs):
            d = d + np.array([0, 0, -gravity]) * (L / segs) * 8 + bend * (L / segs) * 10; d /= np.linalg.norm(d)
            pts.append(pts[-1] + d * L / segs)
        base = len(P)
        for k, q in enumerate(pts):
            t = pts[min(k + 1, segs)] - pts[max(k - 1, 0)]; t /= np.linalg.norm(t) + 1e-9
            a = np.cross(t, [0, 0, 1]); a = a / (np.linalg.norm(a) + 1e-9) if np.linalg.norm(a) > 1e-4 else np.array([1, 0, 0.]); b = np.cross(t, a)
            rr = radius * (1 - k / (segs + .5))
            for j in range(sides):
                ang = 2 * np.pi * j / sides; nv = a * np.cos(ang) + b * np.sin(ang); P.append(q + nv * rr); NN.append(nv)
        for k in range(segs):
            for j in range(sides):
                i0 = base + k * sides + j; i1 = base + k * sides + (j + 1) % sides
                F += [(i0, i0 + sides, i1), (i1, i0 + sides, i1 + sides)]
    return np.array(P, 'f4'), np.array(F, 'i4'), np.array(NN, 'f4')

def beard(rng, style='scholar'):
    """头局部坐标的须（八字须＋颏下一绺）与眉。"""
    roots = []; dirs = []; lens = []
    for s in (1, -1):  # 八字须：从人中两侧向外下
        for i in range(90):
            u = rng.uniform(0, 1); x = s * (.003 + .018 * u); z = .0555 + .004 * rng.uniform(-1, 1) - .003 * u
            y = -.101 + .006 * u * u
            roots.append((x, y, z)); dirs.append((s * (.7 + .3 * u), -.35, -.55 - .4 * u)); lens.append(.012 + .012 * u + rng.uniform(0, .004))
    for i in range(260):  # 颏下一绺，长而垂
        a = rng.uniform(-1, 1); x = .012 * a; z = .02 + .012 * rng.uniform(0, 1) - .004 * a * a; y = -.091 + .004 * abs(a)
        roots.append((x, y, z)); dirs.append((x * 3, -.25, -1)); lens.append(.04 + .035 * (1 - abs(a)) + rng.uniform(0, .01))
    for i in range(60):  # 下唇下一小撮
        x = rng.uniform(-.005, .005); roots.append((x, -.0965, .033)); dirs.append((x * 4, -.3, -1)); lens.append(.012 + rng.uniform(0, .006))
    bp, bf, bn = strands(roots, dirs, lens, .00032, rng, curl=.06, gravity=.18)
    roots = []; dirs = []; lens = []
    for s in (1, -1):  # 眉
        for i in range(110):
            u = rng.uniform(0, 1); x = s * (.01 + .043 * u); z = .1335 + .006 * np.sin(u * np.pi) * .8 - .002 * u + rng.uniform(-.0015, .0015)
            y = -.0965 + .015 * u * u + .002
            roots.append((x, y, z)); dirs.append((s * 1, -.25, .25 - .4 * u)); lens.append(.006 + .004 * rng.uniform(0, 1))
    ep, ef, en = strands(roots, dirs, lens, .00022, rng, curl=.02, gravity=.05, segs=3)
    return (bp, bf, bn), (ep, ef, en)


def body_sdf(L):
    """布料模拟用的身体代理（碰撞体）：比袍瘦，手臂、腿是圆锥，手是椭球。"""
    chest = ellipsoid(L['chest'] + [0, .012, .02], (.132, .092, .15))
    belly = ellipsoid(L['lumbar'] + [0, .0, .07], (.128, .098, .11))
    hips = ellipsoid(L['pelvis'] + [0, .015, -.02], (.158, .13, .09))
    sh = union(cone(L['neck'] + [0, 0, -.03], L['shR'] + [0, 0, -.015], .05, .043), cone(L['neck'] + [0, 0, -.03], L['shL'] + [0, 0, -.015], .05, .043), k=.03)
    neck = cone(L['neck'] + [0, .005, -.05], L['neck'] + [0, -.004, .08], .056, .048)
    torso = union(chest, belly, hips, sh, neck, k=.05)
    legs = union(cone(L['hipR'] + [0, .02, 0], L['kneeR'] + [0, 0, .01], .075, .055), cone(L['hipL'] + [0, .02, 0], L['kneeL'] + [0, 0, .01], .075, .055),
                 cone(L['kneeR'], L['ankleR'] + [0, 0, .0], .05, .045), cone(L['kneeL'], L['ankleL'] + [0, 0, .0], .05, .045), k=.04)
    arms = []
    for s_ in ('R', 'L'):
        shp, el, wr = L['sh' + s_], L['el' + s_], L['wr' + s_]
        d = (wr - el) / np.linalg.norm(wr - el)
        arms += [cone(shp, el, .046, .038), cone(el, wr, .038, .029), ellipsoid(wr + d * .06 + [0, 0, -.01], (.03, .05, .02))]
    return union(torso, legs, *arms, k=.03)
