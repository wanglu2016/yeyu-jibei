# 夜雨寄北 | 立轴：在院里隔着秋池看屋——上是雨里的山与树，中是亮着灯的窗与芭蕉，下是涨起的池水与倒影。光追渲染后装裱（天头、地头、隔水、惊燕、诗堂题字、钤印、天杆地轴）。
# 用法：python scroll.py 输出目录 [宽=2400] [累积=16]
import sys, os, subprocess, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

FONT = os.environ.get('YY_CAPFONT', '/home/claude/tools/fonts/MaShanZheng-Regular.ttf')
INK = (34, 28, 24); SEAL = (172, 40, 30)

def render(out, W=2400, spp=16, aspect=.42):
    import film as fm
    F = fm.Film(1); S = F.S
    pos = np.array([4.8, -11.5, 1.4]); tgt = np.array([1.0, -2.5, 3.6]); d = tgt - pos   # 院中隔着秋池看屋：上为雨里的山，中为亮灯的窗，下为涨起的池水与倒影
    S.cam[0, :3] = pos; S.cam[0, 3:6] = d; S.cam[0, 6:9] = (0, 0, 1); S.cam[0, 9] = 45; S.cam[0, 10] = 36; S.cam[0, 11] = np.linalg.norm(np.array([2.1, -2.2, 1.85]) - pos); S.cam[0, 12] = 16; S.cam[0, 13] = 0
    S.env[0, 19] = 3.1
    path = os.path.join(out, 'scroll.bin'); S.write(path)
    env = dict(os.environ, OMP_NUM_THREADS='2', YY_SPP=str(spp), YY_ASPECT=str(aspect))
    subprocess.check_call([os.path.join(HERE, 'yeyu'), path, str(W), 'still', out, '0'], env=env)
    im = Image.open(os.path.join(out, 'f0000.ppm')); im.save(os.path.join(out, 'scroll_raw.png')); return im

def silk(w, h, base, seed):
    rng = np.random.default_rng(seed); a = np.ones((h, w, 3)) * base
    n = rng.normal(0, 1, (h // 2, w // 2)); n = np.asarray(Image.fromarray(((n - n.min()) / np.ptp(n) * 255).astype('u1')).resize((w, h), Image.BICUBIC), float) / 255 - .5
    weave = (np.sin(np.arange(w) * 2.1)[None, :] * .5 + np.sin(np.arange(h) * 1.9)[:, None] * .5) * .015
    return np.clip(a * (1 + n[..., None] * .05 + weave[..., None]), 0, 255)

def mount(img, out):
    """立轴装裱：画心外一圈绫，上为诗堂题字，天头地头加长，上有惊燕两条，下为地轴。"""
    pw, ph = img.size; m = int(pw * .06)
    shitang = int(pw * .55)  # 诗堂
    tian = int(pw * .55); di = int(pw * .32)
    W = pw + 2 * m * 2; H = ph + shitang + tian + di + 6 * m
    canvas = silk(W, H, np.array([206, 194, 166.]), 1)  # 米色绫
    inner = silk(pw + 2 * m, ph + shitang + 3 * m, np.array([150, 132, 104.]), 2)  # 深一号的隔水
    C = Image.fromarray(canvas.astype('u1')); I = Image.fromarray(inner.astype('u1'))
    x0 = (W - I.size[0]) // 2; y0 = tian; C.paste(I, (x0, y0))
    # 诗堂：浅色纸，题全诗
    sp = Image.fromarray(silk(pw, shitang, np.array([232, 222, 198.]), 3).astype('u1')); d = ImageDraw.Draw(sp)
    poem = ['君問歸期未有期', '巴山夜雨漲秋池', '何當共剪西窗燭', '卻話巴山夜雨時']
    fz = int(shitang * .085); f = ImageFont.truetype(os.environ.get('YY_FONT', '/home/claude/tools/fonts/lxgw.ttf'), fz)
    colw = int(fz * 1.6); xs = pw - int(pw * .16)
    for i, col in enumerate(poem):
        for j, ch in enumerate(col): d.text((xs - i * colw, int(shitang * .12) + j * int(fz * 1.12)), ch, font=f, fill=INK)
    big = ImageFont.truetype(FONT, int(shitang * .16)); t = '夜雨寄北'
    for j, ch in enumerate(t): d.text((int(pw * .2), int(shitang * .1) + j * int(shitang * .19)), ch, font=big, fill=INK)
    small = ImageFont.truetype(os.environ.get('YY_FONT', '/home/claude/tools/fonts/lxgw.ttf'), int(fz * .7))
    for j, ch in enumerate('李商隱詩'): d.text((int(pw * .2) - int(fz * 1.1), int(shitang * .5) + j * int(fz * .8)), ch, font=small, fill=INK)
    sz = int(fz * 1.4); sx, sy = int(pw * .2) - int(fz * 1.15), int(shitang * .5) + 4 * int(fz * .8) + int(fz * .3)
    d.rectangle((sx, sy, sx + sz, sy + sz), fill=SEAL); sf = ImageFont.truetype(FONT, int(sz * .42))
    for k, ch in enumerate('巴山夜雨'): d.text((sx + sz - int(sz * .47) - (k // 2) * int(sz * .44), sy + int(sz * .06) + (k % 2) * int(sz * .44)), ch, font=sf, fill=(240, 220, 200))
    C.paste(sp, ((W - pw) // 2, y0 + m))
    # 画心
    C.paste(img, ((W - pw) // 2, y0 + 2 * m + shitang))
    # 惊燕：天头上两条垂带
    d = ImageDraw.Draw(C); bw = int(pw * .025)
    for s in (-1, 1):
        x = W // 2 + s * int(pw * .22); d.rectangle((x - bw // 2, 0, x + bw // 2, int(tian * .9)), fill=(176, 160, 128))
    # 天杆、地轴
    d.rectangle((0, 0, W, int(m * .5)), fill=(90, 62, 40)); d.rectangle((-int(m * .6), H - int(m * 1.0), W + int(m * .6), H), fill=(60, 40, 28))
    C.save(out, quality=92); return C

if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 2400; spp = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    raw = os.path.join(out, 'scroll_raw.png')
    img = Image.open(raw) if os.path.exists(raw) and os.environ.get('YY_REUSE') else render(out, W, spp)
    mount(img.convert('RGB'), os.path.join(out, 'scroll_mounted.jpg')); print('wrote', out)
