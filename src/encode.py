# 夜雨寄北 | 合成成片：画面 + 竖排诗句（渐入渐出）+ 片尾题名与钤印 + 声音。
# 用法：python encode.py 画面.mp4 声音.wav 输出.mp4 [shots.json] [--online 1280]
import sys, os, json, subprocess, tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.environ.get('YY_CAPFONT', '/home/claude/tools/fonts/MaShanZheng-Regular.ttf')
PAPER = (240, 232, 212)

def probe(path):
    out = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path]).decode().strip()
    w, h = map(int, out.split(',')); return w, h

def vertical(text, H, size_frac=.052, side='right'):
    """一句诗竖排：一个字一行，右侧留白；带柔和的暗影，保证在亮处也看得清。"""
    size = int(H * size_frac); step = int(size * 1.18); font = ImageFont.truetype(FONT, size)
    w = int(size * 2.2); h = step * len(text) + size
    im = Image.new('RGBA', (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for j, ch in enumerate(text):
        d.text(((w - size) // 2, size // 2 + j * step), ch, font=font, fill=PAPER + (255,))
    a = np.asarray(im)[..., 3].astype(float)
    sh = Image.fromarray(a.astype('u1')).filter(ImageFilter.GaussianBlur(size * .18))
    sh = np.asarray(sh, float) * .75
    out = np.zeros((h, w, 4)); out[..., :3] = PAPER; out[..., 3] = a
    base = np.zeros((h, w, 4)); base[..., 3] = sh
    al = out[..., 3:4] / 255; comp = out * al + base * (1 - al); comp[..., 3] = np.maximum(a, sh)
    return Image.fromarray(np.clip(comp, 0, 255).astype('u1'), 'RGBA')

def title(W, H):
    """片尾：《夜雨寄北》李商隐，下钤一方朱文印「巴山夜雨」。"""
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    big = ImageFont.truetype(FONT, int(H * .085)); small = ImageFont.truetype(FONT, int(H * .036))
    t = '夜雨寄北'; x = W // 2 + int(H * .02)
    for j, ch in enumerate(t): d.text((x, int(H * .26) + j * int(H * .1)), ch, font=big, fill=PAPER + (255,))
    s = '唐 李商隐'
    for j, ch in enumerate(s): d.text((x - int(H * .09), int(H * .48) + j * int(H * .045)), ch, font=small, fill=PAPER + (230,))
    # 朱文方印
    sz = int(H * .07); sx, sy = x - int(H * .09), int(H * .74)
    d.rectangle((sx, sy, sx + sz, sy + sz), outline=(176, 42, 32, 235), width=max(2, sz // 14))
    sf = ImageFont.truetype(FONT, int(sz * .4))
    for k, ch in enumerate('巴山夜雨'):
        cx = sx + sz - int(sz * .46) - (k // 2) * int(sz * .44); cy = sy + int(sz * .06) + (k % 2) * int(sz * .44)
        d.text((cx, cy), ch, font=sf, fill=(176, 42, 32, 235))
    return im

def build_overlays(W, H, shots, tmp):
    items = []
    for i, (text, t0, t1) in enumerate(shots['subs']):
        im = vertical(text, H); p = os.path.join(tmp, f'cap{i}.png'); im.save(p)
        x = int(W * .9 - im.size[0] / 2) if i % 2 == 0 else int(W * .1 - im.size[0] / 2); y = int(H * .14)
        items.append((p, x, y, t0, t1, .8))
    im = title(W, H); p = os.path.join(tmp, 'title.png'); im.save(p); items.append((p, 0, 0, 57.0, 60.0, 1.0))
    return items

def encode(video, wav, out, shots_json, online=0, crf=16, preset='slow'):
    shots = json.load(open(shots_json)); W, H = probe(video)
    tmp = tempfile.mkdtemp(); items = build_overlays(W, H, shots, tmp)
    args = ['ffmpeg', '-y', '-loglevel', 'error', '-i', video, '-i', wav]
    for p, *_ in items: args += ['-loop', '1', '-t', '60', '-framerate', '24', '-i', p]
    fc = []; last = '0:v'
    for k, (p, x, y, t0, t1, fd) in enumerate(items):
        fc.append(f'[{k + 2}:v]format=rgba,fade=t=in:st={t0}:d={fd}:alpha=1,fade=t=out:st={t1 - fd}:d={fd}:alpha=1[o{k}]')
        fc.append(f'[{last}][o{k}]overlay={x}:{y}:enable=\'between(t,{t0},{t1})\'[v{k}]'); last = f'v{k}'
    if online: fc.append(f'[{last}]scale={online}:-2:flags=lanczos[vo]'); last = 'vo'
    args += ['-filter_complex', ';'.join(fc), '-map', f'[{last}]', '-map', '1:a', '-c:v', 'libx264', '-preset', preset, '-crf', str(crf), '-pix_fmt', 'yuv420p',
             '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-shortest', out]
    subprocess.check_call(args); return out

if __name__ == '__main__':
    a = sys.argv[1:]; online = 0; crf = None
    if '--online' in a: i = a.index('--online'); online = int(a[i + 1]); a = a[:i] + a[i + 2:]
    if '--crf' in a: i = a.index('--crf'); crf = int(a[i + 1]); a = a[:i] + a[i + 2:]   # 4K 成片要控制体积时用
    sj = a[3] if len(a) > 3 else os.path.join(os.path.dirname(a[0]), 'scene_shots.json')
    encode(a[0], a[1], a[2], sj, online, crf=crf if crf else 16 if not online else 22, preset='slow' if not online else 'medium'); print('wrote', a[2])
