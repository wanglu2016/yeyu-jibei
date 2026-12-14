# 夜雨寄北 | 分段渲染正片：一个镜头一段，原始 RGB 管道给 ffmpeg（libx264 crf 14），编码成功才改成正式文件名；已完成的段跳过，可跨会话续跑。
# 用法：python render_film.py scene.bin 输出目录 [宽=3840] [只渲这些镜头，如 S1,S5]
import sys, os, json, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    scene, out = sys.argv[1], sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 3840
    only = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else None
    shots = json.load(open(scene.replace('.bin', '_shots.json')))['shots']; H = W * 9 // 16; os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, 'render.log'), 'a')
    for name, a, b, _ in shots:
        tag = name.split()[0]
        if only and tag not in only: continue
        dst = os.path.join(out, f'{tag}.mp4'); part = dst + '.part.mp4'
        if os.path.exists(dst): print('skip', tag, flush=True); continue
        t0 = time.time()
        env = dict(os.environ, OMP_NUM_THREADS='2')
        r = subprocess.Popen([os.path.join(HERE, 'yeyu'), scene, str(W), 'range', str(a), str(b)], stdout=subprocess.PIPE, stderr=log, env=env)
        e = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', '24', '-i', '-',
                            '-c:v', 'libx264', '-preset', 'medium', '-crf', '14', '-pix_fmt', 'yuv420p', part], stdin=r.stdout)
        r.wait()
        if r.returncode == 0 and e.returncode == 0:
            n = int(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0', part]).decode().strip() or 0)
            if n == b - a:
                os.replace(part, dst); msg = f'{tag} {b - a} 帧 {time.time() - t0:.0f} 秒（{(time.time() - t0) / (b - a):.1f} 秒/帧）'
                print(msg, flush=True); log.write(msg + '\n'); log.flush(); continue
        print('FAILED', tag, r.returncode, e.returncode, flush=True); sys.exit(1)
    lst = os.path.join(out, 'list.txt')
    with open(lst, 'w') as f:
        for name, *_ in shots: f.write(f"file '{name.split()[0]}.mp4'\n")
    if all(os.path.exists(os.path.join(out, f"{n.split()[0]}.mp4")) for n, *_ in shots):
        subprocess.check_call(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', os.path.join(out, 'film_nocap.mp4')]); print('concat done')

if __name__ == '__main__': main()
