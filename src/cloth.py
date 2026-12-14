# 夜雨寄北 | 袍的布料模拟（Blender Cloth）。
# 做法：袍的光滑外形放松 1–2 厘米作为初始布面，重新网格化成均匀的体素面；身体代理和地面是碰撞体；
# 领口、肩头钉住，腰带一圈先向内收到身体上再钉住；重力下垂挂若干帧，取最后一帧作为袍的静止形状。
import numpy as np, time
from sdf import mesh
import figure as fg

def simulate(L, params, frames=48, voxel=.009, loose=.014, verbose=True):
    import bpy
    t0 = time.time()
    P = dict(params); P['nofolds'] = True; P['loose'] = loose
    robe0, _, _, _ = fg.robe_sdf(L, P)
    rv, rf, rn = mesh(robe0, (-.44, -.64, -.01), (.44, .36, .88), .006)
    body = fg.body_sdf(L)
    bv, bf, bn = mesh(body, (-.4, -.6, -.01), (.4, .3, .9), .01)
    if verbose: print('meshes', len(rv), len(bv), round(time.time() - t0, 1))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.frame_start = 1; sc.frame_end = frames; sc.render.fps = 24
    def obj(name, v, f):
        me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], f.tolist()); me.update()
        ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob
    g = obj('袍', rv, rf)
    rm = g.modifiers.new('remesh', 'REMESH'); rm.mode = 'VOXEL'; rm.voxel_size = voxel; rm.use_smooth_shade = True
    dg = bpy.context.evaluated_depsgraph_get(); me2 = bpy.data.meshes.new_from_object(g.evaluated_get(dg)); g.modifiers.remove(rm); g.data = me2
    nv = len(me2.vertices); V = np.empty(nv * 3); me2.vertices.foreach_get('co', V); V = V.reshape(-1, 3)
    # 钉固：领口、肩头；腰带一圈先收紧
    zb = L['lumbar'][2] + .095
    neck = L['neck']
    rneck = np.linalg.norm((V - neck)[:, :2] * [1, .9], axis=1)
    pin = np.zeros(nv)
    pin[(V[:, 2] > neck[2] - .03) & (rneck < .095)] = 1
    # 肩线：颈根到肩头的一条窄带（只钉上表面）
    for sd in ('R', 'L'):
        a = neck + [0, 0, -.02]; b = L['sh' + sd] + [0, 0, .03]; ab = b - a
        t = np.clip(((V - a) @ ab) / (ab @ ab), 0, 1); dd = np.linalg.norm(V - (a + t[:, None] * ab), axis=1)
        m = (dd < .045) & (V[:, 2] > a[2] - .06 + .0 * t) & (t < .8); pin[m] = np.maximum(pin[m], .8)
    band = (np.abs(V[:, 2] - zb) < .011) & (np.abs(V[:, 0]) < .2) & (V[:, 1] > -.2) & (V[:, 1] < .22)
    c = np.array([0, L['lumbar'][1] + .004, zb])
    d = V[band] - c; d[:, 2] = 0; r = np.linalg.norm(d * [1, 1 / .82, 1], axis=1, keepdims=True)
    V[band] = c + d / r * params.get("cinch", .147)
    V[band, 2] = V[band, 2]
    pin[band] = 1
    me2.vertices.foreach_set('co', V.ravel()); me2.update()
    vg = g.vertex_groups.new(name='pin');
    for w in (1.0, .8):
        idx = np.where(np.isclose(pin, w))[0].tolist()
        if idx: vg.add(idx, w, 'REPLACE')
    b = obj('身', bv, bf); col = b.modifiers.new('col', 'COLLISION'); b.collision.thickness_outer = .004; b.collision.cloth_friction = 12
    fl = obj('地', np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0.]]), np.array([[0, 1, 2], [0, 2, 3]]))
    fl.modifiers.new('col', 'COLLISION'); fl.collision.thickness_outer = .003; fl.collision.cloth_friction = 20
    cl = g.modifiers.new('cloth', 'CLOTH'); s = cl.settings
    s.quality = 6; s.mass = .3; s.tension_stiffness = 15; s.compression_stiffness = params.get("comp", 15); s.shear_stiffness = 10
    s.bending_stiffness = params.get('bend', .5); s.air_damping = 1; s.vertex_group_mass = 'pin'; s.pin_stiffness = 2
    s.tension_damping = 5; s.compression_damping = 5
    cc = cl.collision_settings; cc.distance_min = .003; cc.use_self_collision = False; cc.collision_quality = 3
    cl.point_cache.frame_start = 1; cl.point_cache.frame_end = frames
    for f in range(1, frames + 1):
        sc.frame_set(f)
        if verbose and f % 8 == 0: print('frame', f, round(time.time() - t0, 1), flush=True)
    dg = bpy.context.evaluated_depsgraph_get(); ev = g.evaluated_get(dg); m3 = ev.to_mesh()
    n = len(m3.vertices); out = np.empty(n * 3); m3.vertices.foreach_get('co', out); out = out.reshape(-1, 3)
    m3.calc_loop_triangles(); T = np.empty(len(m3.loop_triangles) * 3, int); m3.loop_triangles.foreach_get('vertices', T)
    # 布面四边形，留给 Blender 工程
    quads = [list(p.vertices) for p in m3.polygons]
    ev.to_mesh_clear()
    return out.astype('f4'), T.reshape(-1, 3).astype('i4'), quads, (bv, bf)

def finish(v, quads, levels=1):
    """细分一级并取平滑法线。"""
    import mh
    P, T, N, _ = mh.subdivide(np.asarray(v, float), quads, {}, levels)
    return P, T, N
