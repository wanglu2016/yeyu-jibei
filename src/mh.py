# 夜雨寄北 | MakeHuman（CC0）基础网格：用宏变形做出约四十岁、偏瘦的东亚男子，取头与双手，细分后接到本作的骨架。
# 数据来自 github.com/makehumancommunity/makehuman（base.obj、default.mhskel、default_weights.mhw、macrodetails 变形，均为 CC0）。
# MakeHuman 坐标：Y 向上、正面 +Z、单位分米；本作：Z 向上、正面 -Y、单位米。
import numpy as np, json, os

MHDIR = os.environ.get('YY_MH', '/home/claude/dl/mh')

def load_base():
    V = []; faces = []; g = None
    for line in open(os.path.join(MHDIR, 'base.obj')):
        if line.startswith('v '): V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('g '): g = line.split()[1]
        elif line.startswith('f '): faces.append((g, [int(t.split('/')[0]) - 1 for t in line.split()[1:]]))
    return np.array(V), faces

def apply_targets(V, targets):
    V = V.copy()
    for name, w in targets:
        if w == 0: continue
        path = os.path.join(MHDIR, 't', name + '.target')
        d = np.loadtxt(path, comments='#')
        if d.size == 0: continue
        d = d.reshape(-1, 4); V[d[:, 0].astype(int)] += w * d[:, 1:4]
    return V

def to_world(P):
    """MakeHuman 分米、Y 上、正面 +Z → 本作米、Z 上、正面 -Y。"""
    P = np.asarray(P, float) * .1; return np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)

def joints(V):
    sk = json.load(open(os.path.join(MHDIR, 'default.mhskel')))
    J = {k: V[np.array(v)].mean(0) for k, v in sk['joints'].items()}
    return sk, J

def subdivide(Vw, quads, groups, levels=2):
    """用 Blender 的 Catmull-Clark 细分，同时插值顶点组。返回 (顶点, 三角, 法线, {组: 权重})。"""
    import bpy
    me = bpy.data.meshes.new('mh_part'); me.from_pydata(Vw.tolist(), [], [list(q) for q in quads]); me.update()
    ob = bpy.data.objects.new('mh_part', me); bpy.context.scene.collection.objects.link(ob)
    names = list(groups.keys())
    for n in names:
        vg = ob.vertex_groups.new(name=n); idx, w = groups[n]
        for i, ww in zip(idx, w): vg.add([int(i)], float(ww), 'REPLACE')
    mod = ob.modifiers.new('sub', 'SUBSURF'); mod.levels = levels; mod.render_levels = levels; mod.quality = 3
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); m2 = ev.to_mesh()
    nv = len(m2.vertices); P = np.empty(nv * 3); m2.vertices.foreach_get('co', P); P = P.reshape(-1, 3)
    m2.calc_loop_triangles(); nt = len(m2.loop_triangles); T = np.empty(nt * 3, int); m2.loop_triangles.foreach_get('vertices', T); T = T.reshape(-1, 3)
    N = np.empty(nv * 3); m2.vertices.foreach_get('normal', N); N = N.reshape(-1, 3)
    W = {n: np.zeros(nv) for n in names}
    gi = {g.index: g.name for g in ob.vertex_groups}
    for v in m2.vertices:
        for g in v.groups:
            if g.group in gi: W[gi[g.group]][v.index] = g.weight
    ev.to_mesh_clear(); bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    return P.astype('f4'), T.astype('i4'), N.astype('f4'), W

def build(params):
    """返回头与双手（米、本作坐标，头在静止直立姿态），以及关节点和各部件的 MakeHuman 骨骼权重。"""
    age = params.get('age', 40.0)
    # MakeHuman 年龄滑块：0.5 = 25 岁，1.0 = 90 岁
    a = .5 + .5 * (age - 25) / 65; old = np.clip((a - .5) / .5, 0, 1); young = 1 - old
    slim = params.get('slim', .45); sex = params.get('sex', 'male')
    T = []
    if sex == 'male':
        T += [('universal-male-young-averagemuscle-minweight', young * slim), ('universal-male-old-averagemuscle-minweight', old * slim),
              ('asian-male-young', young), ('asian-male-old', old)]
    elif sex == 'neutral':   # 男女各半：西窗对坐的「君」，留白
        T += [('universal-male-young-averagemuscle-minweight', .5 * slim), ('universal-female-young-averagemuscle-minweight', .5 * slim),
              ('asian-male-young', .5 * young), ('asian-male-old', .5 * old), ('asian-female-young', .5)]
    else:
        T += [('universal-female-young-averagemuscle-minweight', slim), ('asian-female-young', 1.0)]
    V0, faces = load_base()
    V = apply_targets(V0, T)
    sk, J = joints(V)
    wts = json.load(open(os.path.join(MHDIR, 'default_weights.mhw')))['weights']
    body = [(i, f) for i, (g, f) in enumerate(faces) if g == 'body']
    out = {}
    # ---------- 头：颈根以上
    yn = J['neck01____head'][1]; ycut = yn - .45
    hq = [f for _, f in body if all(V[k][1] > ycut and (V[k][1] > yn + .15 or abs(V[k][0]) < .58) for k in f)]
    hv = sorted(set(k for f in hq for k in f)); remap = {k: i for i, k in enumerate(hv)}
    quads = [[remap[k] for k in f] for f in hq]
    headbones = {'head': ['head'] + [b for b in wts if b.startswith(('oris', 'levator', 'temporalis', 'risorius', 'special', 'orbicularis01', 'orbicularis02', 'tongue', 'eye'))],
                 'jaw': ['jaw'], 'lid.L': ['orbicularis03.L'], 'lid.R': ['orbicularis03.R'], 'lidlo.L': ['orbicularis04.L'], 'lidlo.R': ['orbicularis04.R'],
                 'neck': ['neck01', 'neck02', 'neck03']}
    hvi = np.array(hv); groups = {}
    for g, bones in headbones.items():
        w = np.zeros(len(V))
        for b in bones:
            if b in wts:
                d = np.array(wts[b]);
                if d.size: w[d[:, 0].astype(int)] += d[:, 1]
        groups[g] = (np.arange(len(hv)), w[hvi])
    # 嘴唇：oris 骨的权重和
    lw = np.zeros(len(V))
    for b in wts:
        if b.startswith('oris'):
            d = np.array(wts[b]); lw[d[:, 0].astype(int)] += d[:, 1]
    groups['lips'] = (np.arange(len(hv)), np.clip(lw[hvi], 0, 1))
    Pw = to_world(V[hvi])
    out['head'] = subdivide(Pw, quads, groups, params.get('levels', 2))
    # 牙与舌（张口时可见）
    for nm in ('helper-upper-teeth', 'helper-lower-teeth', 'helper-tongue'):
        fq = [f for g, f in faces if g == nm]; vi = sorted(set(k for f in fq for k in f)); rm = {k: i for i, k in enumerate(vi)}
        out[nm] = subdivide(to_world(V[np.array(vi)]), [[rm[k] for k in f] for f in fq], {}, 1)
    # 睫毛条
    for side in ('l', 'r'):
        fq = [f for g, f in faces if g.startswith(f'helper-{side}-eyelashes')]; vi = sorted(set(k for f in fq for k in f)); rm = {k: i for i, k in enumerate(vi)}
        out['lash.' + side.upper()] = (to_world(V[np.array(vi)]).astype('f4'), [[rm[k] for k in f] for f in fq])
    # 眼球中心与半径
    for side in ('l', 'r'):
        vi = sorted(set(k for g, f in faces if g == f'helper-{side}-eye' for k in f)); P = to_world(V[np.array(vi)])
        c = P.mean(0); out['eye.' + side.upper()] = (c, float(np.linalg.norm(P - c, axis=1).mean()))
    # ---------- 手：腕以外
    for side, sx in (('L', 1), ('R', -1)):
        wj = J[f'wrist.{side}____head']; xcut = wj[0] - sx * .35
        hq = [f for _, f in body if all(sx * (V[k][0] - xcut) > 0 for k in f)]
        hv = sorted(set(k for f in hq for k in f)); remap = {k: i for i, k in enumerate(hv)}; hvi = np.array(hv)
        bones = ['wrist', 'metacarpal1', 'metacarpal2', 'metacarpal3', 'metacarpal4', 'lowerarm02'] + [f'finger{a}-{b}' for a in range(1, 6) for b in range(1, 4)]
        groups = {}
        for b in bones:
            w = np.zeros(len(V)); key = f'{b}.{side}'
            if key in wts:
                d = np.array(wts[key])
                if d.size: w[d[:, 0].astype(int)] = d[:, 1]
            groups[b] = (np.arange(len(hv)), w[hvi])
        jn = {}
        for a in range(1, 6):
            for b in range(1, 4):
                jn[f'finger{a}-{b}'] = (to_world(J[f'finger{a}-{b}.{side}____head']), to_world(J[f'finger{a}-{b}.{side}____tail']))
        jn['wrist'] = (to_world(J[f'wrist.{side}____head']), to_world(J[f'wrist.{side}____tail']))
        out['hand.' + side] = subdivide(to_world(V[hvi]), [[remap[k] for k in f] for f in hq], groups, params.get('levels', 2)) + (jn,)
    out['J'] = {k: to_world(v) for k, v in J.items()}
    return out
