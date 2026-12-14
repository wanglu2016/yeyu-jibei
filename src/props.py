# 夜雨寄北 | 案上与屋里的器物：烛台、蜡烛（烛泪、未剪的烛芯）、案、箕形砚、墨、笔、笔搁、信纸、席、交股剪、茶具
import numpy as np
from sdf import *
from person import cached
from figure import torus_xy

V_ = 3

def lathe(profile, c, seg=64, rot=None):
    """旋转体：profile 为 (r, z) 列表，返回 p, f, n（法线由轮廓求）。"""
    pr = np.asarray(profile, float); n = len(pr); a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    P = []; N = []
    for i in range(n):
        r, z = pr[i]; t = pr[min(i + 1, n - 1)] - pr[max(i - 1, 0)]; nr, nz = t[1], -t[0]; l = np.hypot(nr, nz) + 1e-12; nr /= l; nz /= l
        for ang in a: P.append((r * np.cos(ang), r * np.sin(ang), z)); N.append((nr * np.cos(ang), nr * np.sin(ang), nz))
    F = []
    for i in range(n - 1):
        for j in range(seg):
            p0 = i * seg + j; p1 = i * seg + (j + 1) % seg; F += [(p0, p1, p0 + seg), (p1, p1 + seg, p0 + seg)]
    P = np.array(P) + np.asarray(c, float); return P.astype('f4'), np.array(F, 'i4'), np.array(N, 'f4')

def candlestick(c):
    """白瓷烛台（邢窑式）：承盘、细柄、上盏、插烛的管。轮廓旋转而成。"""
    prof = [(0, 0), (.062, 0), (.068, .004), (.07, .012), (.066, .016), (.03, .02), (.016, .03), (.013, .06), (.012, .14), (.014, .16),
            (.03, .168), (.042, .176), (.045, .183), (.04, .184), (.022, .178), (.012, .182), (.012, .196), (.0115, .198), (0, .198)]
    return lathe(prof, c, 72)

def candle(c, h=.07, r=.0115, seed=3, crater=.006):
    """蜂蜡烛：圆柱，顶上融出浅坑，侧面挂着几道烛泪。c 为烛底中心。"""
    rng = np.random.default_rng(seed); c = A(c)
    body = cyl(c + [0, 0, h / 2], r, h / 2, rad=.002)
    pit = ellipsoid(c + [0, 0, h + .0025], (r * .8, r * .8, crater))
    f = sub(body, pit, .002)
    tears = []
    for k in range(5):
        ang = rng.uniform(0, 2 * np.pi); L = rng.uniform(.015, .05); d = np.array([np.cos(ang), np.sin(ang), 0])
        top = c + d * (r + .0005) + [0, 0, h - .001]; pts = [top]
        for j in range(6):
            pts.append(pts[-1] + np.array([0, 0, -L / 6]) + d * rng.uniform(-.0004, .0008) + np.cross(d, [0, 0, 1]) * rng.uniform(-.0012, .0012))
        rs = [.0028 - .0012 * j / 6 + rng.uniform(0, .0006) for j in range(7)]
        tears.append(chain(pts, rs)); tears.append(sphere(pts[-1] + [0, 0, .0008], rs[-1] * 1.35))
    rim = torus_xy(c + [0, 0, h - .0005], r * .92, .0022)
    f = union(f, *tears, k=.0025); f = union(f, rim, k=.002)
    return f

def wick(base, length=.022, bend=.6, ember=.0022, seed=1):
    """烛芯：细黑弯曲；未剪时顶端结成焦团（烛花）。返回 p,f,n 和顶端位置。"""
    import figure as fg
    pts = []; d = np.array([0, 0, 1.]); p = np.asarray(base, float)
    for i in range(8):
        pts.append(p.copy()); a = bend * i / 7; d = np.array([np.sin(a) * .7, np.sin(a) * .3, np.cos(a)]); p = p + d * length / 7
    pts.append(p.copy())
    f = chain(pts, [.0009] * len(pts))
    if ember > 0: f = union(f, ellipsoid(p, (ember * 1.2, ember * 1.1, ember)), k=.001)
    lo = np.min(pts, 0) - .005; hi = np.max(pts, 0) + .005
    v, F, n = mesh(f, lo, hi, .00025)
    return (v, F, n), p

def desk(c, w=.92, d=.46, h=.33, top=.032):
    """低案：平板面、四腿内收、腿间横枨，黑漆。c 为案面中心地面投影。"""
    c = A(c)
    t = box(c + [0, 0, h - top / 2], (w / 2, d / 2, top / 2), rad=.006)
    lip = box(c + [0, 0, h - top - .01], (w / 2 - .02, d / 2 - .02, .012), rad=.004)
    legs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            a = c + [sx * (w / 2 - .05), sy * (d / 2 - .045), h - top - .01]; b = c + [sx * (w / 2 - .035), sy * (d / 2 - .03), .0]
            legs.append(cone(a, b, .021, .017)); legs.append(ellipsoid(b + [0, 0, .006], (.024, .022, .009)))
        legs.append(cone(c + [sx * (w / 2 - .045), -d / 2 + .04, .07], c + [sx * (w / 2 - .045), d / 2 - .04, .07], .009, .009))
    f = union(t, lip, k=.004); f = union(f, *legs, k=.008)
    return f

def inkstone(c, rot=0.0):
    """箕形砚：前低后高、后有两足，前端深池。c 为砚底中心；返回 (砚, 墨池水面)。"""
    c = A(c); R = rotm(0, 0, rot)
    def L(p): return c + R @ A(p)
    outer = box(L((0, 0, .02)), (.065, .085, .018), R, rad=.012)
    front = ellipsoid(L((0, -.065, .02)), (.065, .045, .03), R)
    body = union(outer, front, k=.02)
    body = inter(body, lambda P: ((P - c) @ R[:, 2]) - (.02 + .1 * ((P - c) @ R[:, 1] + .1)), .002)
    hall = ellipsoid(L((0, -.005, .045)), (.05, .07, .024), R)
    pool = ellipsoid(L((0, -.07, .035)), (.04, .02, .022), R)
    body = sub(body, union(hall, pool, k=.01), .004)
    feet = union(box(L((-.042, .06, .004)), (.012, .014, .006), R, rad=.003), box(L((.042, .06, .004)), (.012, .014, .006), R, rad=.003))
    body = union(body, feet, k=.004)
    return body

def brush(length=.21, r=.0042, tip=.032):
    """毛笔，局部坐标：笔尖在原点，沿 +Z。笔杆竹色、笔头墨湿。返回 [(p,f,n,col,kind)]。"""
    shaft = cyl((0, 0, tip + length / 2), r, length / 2, rad=.001)
    knot = torus_xy((0, 0, tip + .06), r, .0006)
    f1 = union(shaft, knot, k=.0008)
    v1, F1, n1 = mesh(f1, (-.01, -.01, tip - .003), (.01, .01, tip + length + .003), .0005)
    c1 = np.tile([170, 140, 88.], (len(v1), 1)) * (1 + .08 * np.sin(v1[:, 2] * 300))[:, None]
    hair = cone((0, 0, .0006), (0, 0, tip + .002), .0005, r * .95)
    hair = union(hair, ellipsoid((0, 0, tip * .45), (r * .9, r * .9, tip * .35)), k=.004)
    v2, F2, n2 = mesh(hair, (-.008, -.008, -.002), (.008, .008, tip + .005), .00035)
    wet = np.clip((tip * .7 - v2[:, 2]) / (tip * .3), 0, 1)
    c2 = np.tile([96, 80, 60.], (len(v2), 1)) * (1 - wet[:, None] * .9)
    return [(v1, F1, n1, c1, 'bamboo'), (v2, F2, n2, c2, 'ink')]

def letter_texture(text_cols, size=(1600, 1080), font=__import__('os').environ.get('YY_FONT', '/home/claude/tools/fonts/lxgw.ttf'), reveal=1.0, seed=5):
    """信纸贴图：竖排、自右向左，楷书，墨色浓淡随笔划变化，纸有纤维。返回 (H,W,3) uint8。"""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    W, H = size; rng = np.random.default_rng(seed)
    paper = np.ones((H, W, 3)) * np.array([226, 214, 188.])
    fib = rng.normal(0, 1, (H // 4, W // 4)); im = Image.fromarray(((fib - fib.min()) / (np.ptp(fib)) * 255).astype('u1')).resize((W, H), Image.BICUBIC)
    paper *= (1 + (np.asarray(im, float) / 255 - .5) * .06)[..., None]
    ink = Image.new('L', (W, H), 0); d = ImageDraw.Draw(ink); fs = int(H * .085); font_ = ImageFont.truetype(font, fs)
    x = W - fs * 1.6; total = sum(len(c) for c in text_cols); shown = int(round(total * reveal)); k = 0
    for col in text_cols:
        y = fs * 1.2
        for ch in col:
            if k >= shown: break
            jx = rng.normal(0, fs * .03); s = 1 + rng.normal(0, .04)
            d.text((x + jx, y), ch, font=font_, fill=int(255 * (0.82 + .18 * rng.uniform())))
            y += fs * 1.12 * s; k += 1
        x -= fs * 1.45
    ink = ink.filter(ImageFilter.GaussianBlur(.8))
    a = np.asarray(ink, float) / 255
    # 墨的晕：略扩散的一层淡墨
    halo = np.asarray(ink.filter(ImageFilter.GaussianBlur(3)), float) / 255 * .18
    a = np.clip(a + halo, 0, 1)
    out = paper * (1 - a[..., None]) + np.array([16, 14, 13.]) * a[..., None]
    return np.clip(out, 0, 255).astype('u1')

def mat_colors(v, c0=(176, 150, 98), w=.012):
    """草席：经纬编织的明暗。"""
    x, y = v[:, 0], v[:, 1]
    weave = (np.sin(x / w * np.pi) > 0) ^ (np.sin(y / (w * 1.6) * np.pi) > 0)
    k = .88 + .12 * weave + .05 * np.sin(y / w * 9)
    return np.clip(np.outer(k, c0), 0, 255)

def scissors_tang(open_=0.0):
    """唐式交股剪：一根铁条弯成 8 字双环柄，两刃相对。局部坐标：刃尖朝 +X，长约 15 厘米。open_ 为张开程度。"""
    parts = []
    for s in (1, -1):
        a = s * open_ * .12
        R = rotm(0, 0, a)
        def P(x, y, z): return R @ A([x, y, z])
        blade = cone(P(.0, s * .006, 0), P(.085, s * .001, 0), .0038, .0006)
        blade = inter(blade, lambda Q, s=s: np.abs(Q[:, 2]) - .0011, .0004)
        parts.append(blade)
    bar = union(*parts, k=.0015)
    # 8 字柄：两个环由一根弯条连着，在柄端交股
    ring1 = torus_xy((-.022, .012, 0), .011, .0024); ring2 = torus_xy((-.022, -.012, 0), .011, .0024)
    bow = torus_xy((-.052, 0, 0), .016, .0026, 1.0, .7)
    bow = inter(bow, lambda Q: Q[:, 0] + .052, 0)
    f = union(bar, ring1, ring2, k=.003)
    f = union(f, bow, k=.003)
    return f

def lantern(c, r=.15, h=.34):
    """纸灯笼：竹骨纸面的圆筒，上下木圈，提绳。返回 [(p,f,n,col,kind)]；纸面用 window 材质（透光）。"""
    c = np.asarray(c, float); out = []
    prof = [(r * .55, -h / 2), (r * .9, -h * .42), (r, -h * .25), (r, h * .25), (r * .9, h * .42), (r * .55, h / 2)]
    P, F, N = lathe(prof, c, 40)
    rib = 1 - .06 * (np.abs(np.sin(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]) * 12)) < .12)
    out.append((P, F, N, np.outer(rib, [236, 214, 170]), 'window'))
    for z, rr in ((-h / 2, r * .58), (h / 2, r * .58)):
        P, F, N = lathe([(rr - .012, z - .015), (rr + .012, z - .015), (rr + .012, z + .015), (rr - .012, z + .015)], c, 24)
        out.append((P, F, N, (70, 40, 26), 'wood'))
    return out
