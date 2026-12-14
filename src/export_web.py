# 夜雨寄北 | 导出交互网页的数据：两处场景按材质合并、减面；三个人的骨架、蒙皮与动作；道具、灯、焰、机位的轨道。
# 输出 web/data/{tier}_{part}.js，内容是 window.YYD['名'] = {h: 头信息, b: base64 二进制}。tier = std | lite。
# 用法：python export_web.py 网页目录
import sys, os, json, base64, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scenefile import KIND
import film as fm

KNAME = {v: k for k, v in KIND.items()}
TIERS = {'std': dict(budget_b=900000, budget_x=360000, people=1.0, plants=1.0), 'lite': dict(budget_b=260000, budget_x=110000, people=.35, plants=1.0)}

def decimate(P, F, extra, ratio):
    """Blender 的塌缩减面；extra 是逐顶点属性（颜色、骨骼索引与权重），减面后按最近原顶点取回。"""
    if ratio >= .999 or len(F) < 200: return P, F, extra
    import bpy
    from scipy.spatial import cKDTree
    me = bpy.data.meshes.new('d'); me.from_pydata(P.tolist(), [], F.tolist()); me.update()
    ob = bpy.data.objects.new('d', me); bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new('dec', 'DECIMATE'); m.ratio = max(.01, ratio); m.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); m2 = ev.to_mesh()
    nv = len(m2.vertices); Q = np.empty(nv * 3); m2.vertices.foreach_get('co', Q); Q = Q.reshape(-1, 3)
    m2.calc_loop_triangles(); T = np.empty(len(m2.loop_triangles) * 3, int); m2.loop_triangles.foreach_get('vertices', T)
    ev.to_mesh_clear(); bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    _, idx = cKDTree(P).query(Q)
    return Q, T.reshape(-1, 3), {k: v[idx] for k, v in extra.items()}

def normals(P, F):
    N = np.zeros_like(P); fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

class Pack:
    def __init__(self): self.buf = bytearray(); self.items = {}
    def add(self, name, arr):
        a = np.ascontiguousarray(arr); pad = (-len(self.buf)) % 8; self.buf += b'\0' * pad
        self.items[name] = dict(o=len(self.buf), n=int(a.size), t=a.dtype.str, s=list(a.shape)); self.buf += a.tobytes()
    def js(self, path, key, header):
        header = dict(header, items=self.items)
        with open(path, 'w') as f:
            f.write('window.YYD=window.YYD||{};YYD[%s]={h:%s,b:"' % (json.dumps(key), json.dumps(header, ensure_ascii=False)))
            f.write(base64.b64encode(bytes(self.buf)).decode()); f.write('"};\n')
        return os.path.getsize(path)

def export(webdir):
    t0 = time.time(); F = fm.Film(fm.N); S = F.S; out = os.path.join(webdir, 'data'); os.makedirs(out, exist_ok=True)
    fr12 = np.arange(0, fm.N, 2)
    # 静态与摆动物体：世界坐标，按（场景，材质）归并
    groups = {}
    # 山体：网页里不减原网格（会出长条碎面），按同一高度函数另铺一张粗的放射网格
    from sdf import fbm
    H = F.B.H; nr, na = 90, 300
    rr = 3.0 * (6000 / 3.0) ** (np.arange(nr) / (nr - 1)); aa = np.linspace(0, 2 * np.pi, na, endpoint=False)
    R_, A_ = np.meshgrid(rr, aa, indexing='ij'); X = (R_ * np.cos(A_)).ravel(); Y = (R_ * np.sin(A_)).ravel(); TP = np.stack([X, Y, H(X, Y)], 1)
    idx = np.arange(nr * na).reshape(nr, na); a0 = idx[:-1, :]; a1 = idx[:-1, np.r_[1:na, 0]]; b0 = idx[1:, :]; b1 = idx[1:, np.r_[1:na, 0]]
    TF = np.concatenate([np.stack([a0.ravel(), b0.ravel(), a1.ravel()], 1), np.stack([a1.ravel(), b0.ravel(), b1.ravel()], 1)])
    TN = normals(TP, TF); TC = np.outer(1 + .2 * fbm(TP, 60, 2, 2), [54, 62, 46]); TC = np.where((TN[:, 2] < .75)[:, None], TC * .8 + np.array([70, 66, 60.]) * .2, TC)
    groups[('b', 'moss', -1, 0, 2)] = [(TP, TF, np.c_[np.clip(TC, 0, 255), np.zeros(len(TP))], None)]
    for (m, M) in S.stat:
        Mm = S.meshes[m]
        if KNAME[Mm['kind']] == 'moss' and len(Mm['p']) > 150000: continue   # 原山体网格
        P = Mm['p'] @ M[:3, :3].T + M[:3, 3]; setn = 'x' if P[:, 0].mean() > 200 else 'b'
        Fm = Mm['f']; cen = P[Fm].mean(1); nearf = np.ones(len(Fm), bool) if setn == 'x' else np.hypot(cen[:, 0], cen[:, 1]) < 30
        for near in (1, 0):   # 院内近物少减面，院外山林多减：逐三角形分开
            sel = Fm[nearf == bool(near)]
            if not len(sel): continue
            used = np.unique(sel); remap = np.full(len(P), -1); remap[used] = np.arange(len(used))
            uv = Mm['uv'][used] if Mm['uv'] is not None else None
            groups.setdefault((setn, KNAME[Mm['kind']], Mm['tex'], 0, near), []).append((P[used], remap[sel], Mm['c'][used], uv))
    for (m, M, Pp) in S.sway:
        Mm = S.meshes[m]; P = Mm['p'] @ M[:3, :3].T + M[:3, 3]; groups.setdefault(('b', KNAME[Mm['kind']], -1, 1, 1), []).append((P, Mm['f'], Mm['c'], None))
    rig_meta = []
    for tier, cfg in TIERS.items():
        size = 0
        for setn in ('b', 'x'):
            pk = Pack(); meta = []
            keys = [k for k in groups if k[0] == setn]
            tot = {n: sum(sum(len(g[1]) for g in groups[k]) for k in keys if k[4] == n) for n in (0, 1)}; budget = cfg['budget_' + setn] - sum(len(groups[k][0][1]) for k in keys if k[4] == 2)
            bn = min(tot[1], budget * .72); rat = {1: min(1.0, bn / max(1, tot[1])), 0: min(1.0, (budget - bn) / max(1, tot[0]))}
            print(tier, setn, 'near', tot[1], 'far', tot[0], 'ratio', rat, flush=True)
            for k in keys:
                parts = groups[k]; Ps = []; Fs = []; Cs = []; Us = []; off = 0
                for P, Fc, C, uv in parts:
                    Ps.append(P); Fs.append(Fc.astype(np.int64) + off); Cs.append(C); Us.append(uv if uv is not None else np.zeros((len(P), 2), 'f4')); off += len(P)
                P = np.concatenate(Ps).astype('f8'); Fc = np.concatenate(Fs); C = np.concatenate(Cs); U = np.concatenate(Us)
                ratio = 1.0 if k[4] == 2 else min(1.0, max(rat[k[4]], .4)) if k[3] else rat[k[4]]   # 芭蕉等摆动的植物减太狠会碎成条
                if k[1] in ('letter', 'window', 'wick', 'eye', 'glow', 'water'): ratio = 1.0
                if k[1] == 'moss': ratio *= .5
                P, Fc, ex = decimate(P, Fc, dict(c=C, u=U), ratio)
                N = normals(P, Fc)
                nm = f'{k[1]}_{k[2]}_{k[3]}_{k[4]}'
                pk.add(nm + '.p', P.astype('f4')); pk.add(nm + '.n', np.clip(N * 127, -127, 127).astype('i1')); pk.add(nm + '.c', ex['c'][:, :4].astype('u1'))
                if k[2] >= 0: pk.add(nm + '.u', ex['u'].astype('f4'))
                pk.add(nm + '.i', Fc.astype('u4').ravel())
                meta.append(dict(name=nm, kind=k[1], tex=k[2], sway=k[3]))
            if setn == 'b':
                for i, t in enumerate(S.tex):
                    from PIL import Image; import io
                    bio = io.BytesIO(); Image.fromarray(t).resize((800, 540)).save(bio, 'JPEG', quality=85); pk.add(f'tex{i}', np.frombuffer(bio.getvalue(), 'u1'))
            size += pk.js(os.path.join(out, f'{tier}_{setn}.js'), f'{tier}_{setn}', dict(meshes=meta))
            print(tier, setn, round(size / 1e6, 1), 'MB', round(time.time() - t0, 1), flush=True)
        # 人物
        pk = Pack(); people = []
        for key, P_, place in (('poet', F.poet, F.B.place), ('poet2', F.poet2, F.X.place_poet), ('jun', F.jun, F.X.place_jun)):
            rig = P_.rig; q = F.anim[key][0][fr12].astype('f4')
            pk.add(key + '.q', np.round(q * 32767).astype('i2')); pk.add(key + '.head', np.array(rig.head, 'f4')); pk.add(key + '.par', np.array(rig.parent, 'i2'))
            parts = []
            for p in P_.parts:
                cap = {'袍': 36000, '脸': 42000, '须': 16000, '眉': 6000, '带': 8000, '幞头': 12000, '手.R': 16000, '手.L': 16000}.get(p['name'], 12000)
                ratio = min(1.0, cfg['people'] * cap / max(1, len(p['f'])))
                Pq, Fq, ex = decimate(p['p'].astype('f8'), p['f'].astype(np.int64), dict(c=np.c_[p['col'], np.zeros(len(p['p']))], bi=p['bi'], bw=p['bw']), ratio)
                nm = key + '.' + p['name']; N = normals(Pq, Fq)
                pk.add(nm + '.p', Pq.astype('f4')); pk.add(nm + '.n', np.clip(N * 127, -127, 127).astype('i1')); pk.add(nm + '.c', ex['c'].astype('u1'))
                pk.add(nm + '.bi', ex['bi'].astype('u1')); pk.add(nm + '.bw', ex['bw'].astype('u1')); pk.add(nm + '.i', Fq.astype('u4').ravel())
                parts.append(dict(name=nm, kind=p['kind']))
            people.append(dict(key=key, place=np.asarray(place).tolist(), parts=parts, bones=rig.names))
        # 轨道：道具（12 帧/秒）、机位（24 帧/秒）、灯与焰（12 帧/秒）、环境
        for k, (m, Ms) in enumerate(S.rigid):
            pk.add(f'rigid{k}.M', Ms[fr12].astype('f4'))
            Mm = S.meshes[m]; Pq, Fq, ex = Mm['p'].astype('f8'), Mm['f'].astype(np.int64), dict(c=Mm['c'])
            if KNAME[Mm['kind']] not in ('letter', 'wick'): Pq, Fq, ex = decimate(Pq, Fq, ex, min(1.0, cfg['people'] * 12000 / max(1, len(Fq))))
            pk.add(f'rigid{k}.p', Pq.astype('f4')); pk.add(f'rigid{k}.n', np.clip(normals(Pq, Fq) * 127, -127, 127).astype('i1')); pk.add(f'rigid{k}.c', ex['c'].astype('u1')); pk.add(f'rigid{k}.i', Fq.astype('u4').ravel())
        pk.add('cam', S.cam.astype('f4')); pk.add('env', S.env[fr12].astype('f4'))
        for k, (typ, Pp) in enumerate(S.lights): pk.add(f'light{k}', Pp[fr12].astype('f4'))
        for k, Pf in enumerate(S.flames): pk.add(f'flame{k}', Pf[fr12].astype('f4'))
        hdr = dict(people=people, rigid=[KNAME[S.meshes[m]['kind']] for m, _ in S.rigid], lights=[t for t, _ in S.lights], nflame=len(S.flames), shots=fm.SHOTS, subs=fm.SUBS, fps=fm.FPS, frames=fm.N,
                   trim=fm.T_TRIM, water=[float(fm.st.WATER0), float(fm.st.WATER1)], pond=dict(c=fm.st.POND_C.tolist(), ax=list(fm.st.POND_AX)),
                   moon=F.X.moon_dir.tolist(), table=F.X.table_c.tolist(), window_b=F.B.window['c'].tolist(), flame_b=F.B.flame_base.tolist(), flame_x=F.X.flame_base.tolist(), lantern=F.B.lantern_c.tolist())
        size += pk.js(os.path.join(out, f'{tier}_people.js'), f'{tier}_people', hdr)
        print(tier, 'total', round(size / 1e6, 1), 'MB', round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    export(sys.argv[1])
