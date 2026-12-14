# 夜雨寄北 | 程序合成的声音：雨（室外／屋内闷声）、芭蕉上的大雨点、檐滴、池面滴答、写字的笔声、烛芯细响、
# 剪烛的金属声、西窗外的秋虫、室内底噪，以及一段古琴（拨弦物理模型，带吟猱滑音与泛音）。
# 用法：python sound.py 输出.wav [shots.json]
import sys, json, numpy as np
from scipy.signal import lfilter, butter, sosfilt, fftconvolve

SR = 48000; DUR = 60.0; N = int(SR * DUR)
rng = np.random.default_rng(853)

def env_curve(points):
    """[(秒, 值), ...] 折线包络。"""
    t = np.arange(N) / SR; xs, ys = zip(*points); return np.interp(t, xs, ys)

def bp(x, lo, hi, order=2):
    sos = butter(order, [lo, hi], 'band', fs=SR, output='sos'); return sosfilt(sos, x)
def lp(x, f, order=2):
    sos = butter(order, f, 'low', fs=SR, output='sos'); return sosfilt(sos, x)
def hp(x, f, order=2):
    sos = butter(order, f, 'high', fs=SR, output='sos'); return sosfilt(sos, x)

def pink(n):
    w = rng.normal(0, 1, n); b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]; a = [1, -2.494956002, 2.017265875, -0.522189400]
    return lfilter(b, a, w)

def reverb(x, t60=2.2, mix=.25, pre=.015):
    n = int(SR * t60); t = np.arange(n) / SR
    ir = rng.normal(0, 1, n) * np.exp(-6.9 * t / t60); ir = lp(ir, 5000); ir[:int(pre * SR)] = 0; ir /= np.sqrt((ir ** 2).sum())
    wet = fftconvolve(x, ir)[:len(x)]; return x * (1 - mix) + wet * mix * 3

def place(buf, sig, t, gain=1.0, pan=0.0):
    i = int(t * SR); j = min(N, i + len(sig))
    if j <= i or i < 0: return
    l = np.sqrt(.5 * (1 - pan)); r = np.sqrt(.5 * (1 + pan))
    buf[0, i:j] += sig[:j - i] * gain * l; buf[1, i:j] += sig[:j - i] * gain * r

# ---------------------------------------------------------------- 雨
def rain_bed(shots):
    out = np.zeros((2, N))
    # 室外：宽带的沙沙（两层粉噪，分别带通），屋内：低通后变闷
    for ch in range(2):
        a = bp(pink(N), 300, 9000) * .5 + bp(rng.normal(0, 1, N), 2500, 12000) * .25
        out[ch] = a
    inside = lp(out, 700) * 2.2
    t = np.arange(N) / SR
    # 各镜头室外/室内的比例与雨声大小
    e_out = env_curve([(0, 0), (1.2, .9), (14, 1.0), (21, 1.0), (21.6, .05), (34.5, .02), (35.2, 0), (55.6, 0), (57, .9), (58.5, .9), (60, 0)])
    e_in = env_curve([(20.8, 0), (21.6, .55), (28.5, .5), (30, .25), (34.8, .1), (35.2, 0)])
    return out * e_out + inside * e_in

def drop_hit(freq, dec, n=None, noise=.3):
    n = n or int(SR * dec * 5); t = np.arange(n) / SR
    s = np.sin(2 * np.pi * freq * t * (1 + .3 * np.exp(-t / .004))) * np.exp(-t / dec) + noise * rng.normal(0, 1, n) * np.exp(-t / (dec * .3))
    return s

def rain_events():
    out = np.zeros((2, N))
    # 芭蕉叶上的大雨点（S2 最明显，S9 也有）：低沉的「嗒」
    for t0, t1, rate, g in ((7, 14, 9, .5), (1, 7, 3, .25), (56, 59, 5, .35), (14, 21, 2, .2)):
        for i in range(int((t1 - t0) * rate)):
            t = rng.uniform(t0, t1); f = rng.uniform(140, 320); s = drop_hit(f, rng.uniform(.012, .03), noise=.5)
            s = lp(s, 2500); place(out, s, t, g * rng.uniform(.4, 1), rng.uniform(-.7, .7))
    # 檐滴：成串、有节奏
    for t0, t1, g in ((1, 21, .18), (56, 60, .2), (21, 35, .06)):
        for k in range(5):
            per = rng.uniform(.35, .9); ph = rng.uniform(0, per); pan = rng.uniform(-.8, .8); f = rng.uniform(900, 1700)
            t = t0 + ph
            while t < t1:
                place(out, drop_hit(f * rng.uniform(.95, 1.05), .006, noise=.15), t, g, pan); t += per * rng.uniform(.85, 1.15)
    # 池面：带上滑的「叮」（气泡共振）
    for i in range(160):
        t = rng.uniform(14, 21); n = int(SR * .05); tt = np.arange(n) / SR; f0 = rng.uniform(1200, 2600)
        s = np.sin(2 * np.pi * np.cumsum(f0 * (1 + 2.5 * tt / .05)) / SR) * np.exp(-tt / .012)
        place(out, s, t, .12 * rng.uniform(.3, 1), rng.uniform(-.6, .6))
    return out

# ---------------------------------------------------------------- 屋里
def interior(trim_t):
    out = np.zeros((2, N))
    # 写字：笔毫擦纸的细声，随字起落（21–25.3 秒）
    t = np.arange(N) / SR
    brush = hp(rng.normal(0, 1, N), 2000) * (np.sin(2 * np.pi * t / .9 * 3) > .2) * ((t > 21.2) & (t < 25.3)) * .05
    out += lp(brush, 6000)
    # 烛芯：偶尔一声噼啪，S5 多一些
    for t0, t1, r in ((21, 29, 1.2), (29, 35, 3), (35, 36.4, 4)):
        for i in range(int((t1 - t0) * r)):
            tt = rng.uniform(t0, t1); s = hp(rng.normal(0, 1, int(SR * .01)), 3000) * np.exp(-np.arange(int(SR * .01)) / (SR * .002))
            place(out, s, tt, .25, rng.uniform(-.2, .2))
    # 剪烛：两刃一合，短促的金属声和一点余振
    n = int(SR * .6); tt = np.arange(n) / SR
    clip = sum(np.sin(2 * np.pi * f * tt) * np.exp(-tt / d) for f, d in ((3150, .05), (4720, .03), (6800, .02), (1980, .08))) * .25 + hp(rng.normal(0, 1, n), 3000) * np.exp(-tt / .004) * .8
    place(out, clip, trim_t - .01, .55, -.1)
    # 烛焰一亮：轻轻一声「呼」
    n = int(SR * .9); tt = np.arange(n) / SR; wh = bp(rng.normal(0, 1, n), 150, 900) * np.sin(np.pi * np.clip(tt / .9, 0, 1)) ** 2
    place(out, wh, trim_t + .05, .12)
    return out

def crickets(t0, t1, g=.08):
    out = np.zeros((2, N))
    for k in range(4):
        f = rng.uniform(4200, 5200); pan = rng.uniform(-.9, .9); chirp_len = rng.uniform(.012, .02); pulses = rng.integers(3, 6); gap = rng.uniform(.5, 1.2)
        t = t0 + rng.uniform(0, 1)
        while t < t1:
            n = int(SR * chirp_len); tt = np.arange(n) / SR
            for p in range(pulses):
                s = np.sin(2 * np.pi * f * tt) * np.sin(np.pi * tt / chirp_len) ** 2
                place(out, s, t + p * chirp_len * 1.6, g * rng.uniform(.6, 1), pan)
            t += gap * rng.uniform(.7, 1.3)
    return lp(out, 7000)

def room_tone(t0, t1, g=.02):
    x = lp(pink(N), 400) * g; e = env_curve([(t0 - .5, 0), (t0, 1), (t1, 1), (t1 + .5, 0)]); return np.stack([x * e, np.roll(x, 2400) * e])

# ---------------------------------------------------------------- 古琴
def ks_note(freq, dur, bright=.5, slide=None, vib=0.0):
    """拨弦：Karplus–Strong；slide=(终止频率比, 起时, 历时)；vib 为吟（慢颤）的深度。"""
    n = int(SR * dur); L = max(2, int(SR / freq)); g = .9985
    exc = rng.normal(0, 1, L) * np.hanning(L) ** .3; exc = lfilter([1 - bright], [1, -bright], exc)
    x = np.zeros(n); x[:L] = exc
    a = np.zeros(L + 2); a[0] = 1; a[L] = -g * .5; a[L + 1] = -g * .5
    y = lfilter([1], a, x)
    t = np.arange(n) / SR
    rate = np.ones(n)
    if slide:
        r, ts, td = slide; k = np.clip((t - ts) / td, 0, 1); rate = rate * (1 + (r - 1) * (k * k * (3 - 2 * k)))
    if vib: rate = rate * (1 + vib * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - .25) / .4, 0, 1))
    idx = np.cumsum(rate); idx = idx[idx < n - 1]
    y = np.interp(idx, np.arange(n), y)
    # 琴身：几个低频共振
    body = sum(bp(y, f * .8, f * 1.25, 1) * gg for f, gg in ((110, .5), (230, .35), (420, .25))) + y * .6
    return body * np.exp(-np.arange(len(body)) / SR / (dur * .6))

def harmonic(freq, dur):
    t = np.arange(int(SR * dur)) / SR
    return (np.sin(2 * np.pi * freq * t) + .3 * np.sin(2 * np.pi * freq * 2 * t) + .12 * np.sin(2 * np.pi * freq * 3 * t)) * np.exp(-t / (dur * .35)) * (1 - np.exp(-t / .003))

def guqin():
    out = np.zeros((2, N))
    # 正调：C D F G A c d（以 C=65.4 Hz 起算的低音区）
    C = 65.41; s = {'C': C, 'D': C * 9 / 8, 'F': C * 4 / 3, 'G': C * 3 / 2, 'A': C * 5 / 3}
    def P(nm, oct=1): return s[nm] * (2 ** oct)
    score = [  # (秒, 音, 八度, 时值, 类型)
        (.6, 'C', 1, 4.0, 'p'), (2.8, 'G', 1, 3.5, 'p'), (5.2, 'A', 1, 3.0, 'slideF'),
        (9.4, 'D', 2, 3.0, 'p'), (11.8, 'C', 2, 2.6, 'vib'), (15.2, 'A', 1, 3.5, 'p'), (18.6, 'G', 1, 4.0, 'slideA'),
        (22.0, 'F', 1, 4.0, 'vib'), (26.4, 'D', 1, 4.0, 'p'), (30.2, 'C', 1, 5.0, 'slideD'),
        (35.6, 'G', 3, 3.0, 'h'), (36.4, 'C', 3, 3.0, 'h'), (38.6, 'A', 2, 3.0, 'p'), (40.4, 'G', 2, 2.6, 'p'), (42.0, 'D', 2, 3.0, 'vib'),
        (44.6, 'C', 2, 2.4, 'p'), (45.8, 'D', 2, 2.0, 'p'), (47.0, 'F', 2, 3.0, 'slideG'), (49.6, 'G', 2, 3.0, 'vib'),
        (51.4, 'C', 3, 4.0, 'h'), (52.6, 'G', 3, 4.0, 'h'), (54.0, 'C', 4, 4.0, 'h'),
        (56.4, 'C', 1, 4.0, 'p'), (56.42, 'G', 1, 4.0, 'p')]
    ratio = {'slideF': 4 / 3 / (5 / 3), 'slideA': (5 / 3) / (3 / 2), 'slideD': 9 / 8, 'slideG': (3 / 2) / (4 / 3)}
    for t, nm, o, d, kind in score:
        f = P(nm, o)
        if kind == 'h': sig = harmonic(f, d) * .1
        elif kind.startswith('slide'): sig = ks_note(f, d, .55, slide=(ratio[kind], .5, .9))
        elif kind == 'vib': sig = ks_note(f, d, .5, vib=.006)
        else: sig = ks_note(f, d, .5)
        place(out, sig / (np.abs(sig).max() + 1e-9) * (.3 if kind == 'h' else 1), t, .32, rng.uniform(-.25, .25))
    return reverb(out[0], 3.0, .35), reverb(out[1], 3.0, .35)

def build(path, shots=None):
    trim = 36.4
    if shots: trim = json.load(open(shots))['trim']
    mix = rain_bed(None) * .22 + rain_events() * .8 + interior(trim) + crickets(35.4, 55.8) + room_tone(35, 56)
    gl, gr = guqin(); mix += np.stack([gl, gr]) * .9
    # 总体：开头淡入、结尾淡出、限幅
    e = env_curve([(0, 0), (.8, 1), (58.2, 1), (60, 0)]); mix *= e
    mix = np.tanh(mix * 1.1) * .9; mix /= max(1e-9, np.abs(mix).max()) / .89
    import wave
    data = (mix.T * 32767).astype('<i2')
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(data.tobytes())

if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None); print('wrote', sys.argv[1])
