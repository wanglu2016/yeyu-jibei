# 夜雨寄北 | 生成可编辑的 Blender 工程（.blend）：两处场景、三个带骨架的人、全片动画、机位与九个镜头标记、灯、声音、读我与源码。
# 用法：python blend.py 输出.blend 声音.wav [frames]
# 打开后按 F12 用 Cycles 渲染当前帧；雨丝在 Blender 里用粒子近似，成片里的雨、涟漪、体积烛焰由 src/render/yeyu.cpp 生成。
import sys, os, glob, numpy as np, time
import bpy
from mathutils import Matrix, Quaternion, Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scenefile import KIND
import film as fm

KNAME = {v: k for k, v in KIND.items()}
MATDEF = {  # 粗糙度, 金属, 高光, 透光/次表面, 其他
    'earth': (.9, 0, .3), 'stone': (.6, 0, .4), 'wood': (.5, 0, .4), 'plaster': (.9, 0, .2), 'tile': (.55, 0, .4), 'window': (.9, 0, .2),
    'skin': (.5, 0, .4), 'cloth': (.8, 0, .2), 'silk': (.35, 0, .5), 'gauze': (.45, 0, .4), 'leaf': (.4, 0, .5), 'water': (.02, 0, .5),
    'glaze': (.07, 0, .6), 'iron': (.38, 1, .5), 'bronze': (.3, 1, .5), 'wax': (.32, 0, .4), 'eye': (.05, 0, .6), 'letter': (.75, 0, .2),
    'ink': (.12, 0, .6), 'lacquer': (.1, 0, .6), 'mat': (.85, 0, .2), 'bamboo': (.35, 0, .5), 'wick': (.9, 0, .1), 'bark': (.9, 0, .2),
    'moss': (.9, 0, .2), 'glow': (.5, 0, .2), 'hair': (.35, 0, .5), 'lotus': (.6, 0, .3), 'cornea': (.03, 0, .6)}

def material(kind, tex_img=None):
    name = '材质_' + kind
    if name in bpy.data.materials and tex_img is None: return bpy.data.materials[name]
    m = bpy.data.materials.new(name if tex_img is None else name + '_贴图'); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']
    r, met, spec = MATDEF.get(kind, (.6, 0, .4)); b.inputs['Roughness'].default_value = r; b.inputs['Metallic'].default_value = met
    ca = nt.nodes.new('ShaderNodeVertexColor'); ca.layer_name = '颜色'
    if tex_img is not None:
        ti = nt.nodes.new('ShaderNodeTexImage'); ti.image = tex_img; mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'; mix.blend_type = 'MULTIPLY'; mix.inputs[0].default_value = 1
        nt.links.new(ca.outputs['Color'], mix.inputs[6]); nt.links.new(ti.outputs['Color'], mix.inputs[7]); nt.links.new(mix.outputs[2], b.inputs['Base Color'])
    else: nt.links.new(ca.outputs['Color'], b.inputs['Base Color'])
    if kind in ('skin', 'wax'):
        b.inputs['Subsurface Weight'].default_value = .25 if kind == 'skin' else .5; b.inputs['Subsurface Radius'].default_value = (.01, .004, .002) if kind == 'skin' else (.02, .012, .006)
    if kind in ('window', 'leaf', 'lotus', 'letter'):
        tr = nt.nodes.new('ShaderNodeBsdfTranslucent'); mx = nt.nodes.new('ShaderNodeMixShader'); mx.inputs[0].default_value = .45 if kind == 'window' else .25
        nt.links.new(ca.outputs['Color'], tr.inputs['Color']); out = nt.nodes['Material Output']
        nt.links.new(b.outputs[0], mx.inputs[1]); nt.links.new(tr.outputs[0], mx.inputs[2]); nt.links.new(mx.outputs[0], out.inputs['Surface'])
    if kind == 'water':
        b.inputs['Transmission Weight'].default_value = .9; b.inputs['IOR'].default_value = 1.333; b.inputs['Base Color'].default_value = (.05, .08, .07, 1)
    if kind == 'glow':
        b.inputs['Emission Color'].default_value = (1, .6, .3, 1); b.inputs['Emission Strength'].default_value = 3
    return m

def make_mesh(name, M, coll, tex=None):
    me = bpy.data.meshes.new(name)
    nv = len(M['p']); nf = len(M['f'])
    me.vertices.add(nv); me.vertices.foreach_set('co', M['p'].astype('f4').ravel())
    me.loops.add(nf * 3); me.loops.foreach_set('vertex_index', M['f'].astype('i4').ravel())
    me.polygons.add(nf); me.polygons.foreach_set('loop_start', np.arange(0, nf * 3, 3, dtype='i4')); me.polygons.foreach_set('loop_total', np.full(nf, 3, 'i4'))
    me.update(calc_edges=True); me.validate(clean_customdata=False)
    ca = me.color_attributes.new('颜色', 'BYTE_COLOR', 'POINT'); c = np.ones((nv, 4), 'f4'); c[:, :3] = (M['c'][:, :3] / 255.0) ** 2.2; ca.data.foreach_set('color', c.ravel())
    if M['uv'] is not None:
        uvl = me.uv_layers.new(name='UV'); uv = M['uv'].reshape(-1, 2)[M['f'].ravel()]; uvl.data.foreach_set('uv', uv.astype('f4').ravel())
    me.polygons.foreach_set('use_smooth', np.ones(nf, bool))
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    kind = KNAME[M['kind']]; ob.data.materials.append(material(kind, tex))
    return ob

def coll(name, parent=None):
    c = bpy.data.collections.new(name); (parent or bpy.context.scene.collection).children.link(c); return c

def build(out, wav, frames):
    t0 = time.time()
    F = fm.Film(frames); S = F.S
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene; sc.name = '夜雨寄北'; sc.frame_start = 1; sc.frame_end = frames; sc.render.fps = 24
    sc.render.engine = 'CYCLES'; sc.cycles.samples = 128; sc.cycles.use_denoising = True; sc.render.resolution_x = 3840; sc.render.resolution_y = 2160; sc.render.resolution_percentage = 50
    sc.render.use_motion_blur = True; sc.unit_settings.system = 'METRIC'
    imgs = []
    for i, t in enumerate(S.tex):
        im = bpy.data.images.new(f'信纸_{i}', t.shape[1], t.shape[0]); px = np.ones((t.shape[0], t.shape[1], 4), 'f4'); px[..., :3] = (t[::-1] / 255.0); im.pixels.foreach_set(px.ravel()); im.pack(); imgs.append(im)
    C_b = coll('今夜·巴山'); C_x = coll('他日·西窗'); C_p = coll('人物'); C_a = coll('动画道具'); C_l = coll('灯'); C_c = coll('镜头')
    # 静态与摆动物体：按世界位置归到两处场景
    def where(P): return C_x if np.mean(P[:, 0]) > 200 else C_b
    for k, (m, M) in enumerate(S.stat):
        Mm = S.meshes[m]; P = Mm['p'] @ M[:3, :3].T + M[:3, 3]
        ob = make_mesh(f'{KNAME[Mm["kind"]]}_{k}', dict(Mm, p=P), where(P), imgs[Mm['tex']] if Mm['tex'] >= 0 else None)
    for k, (m, M, Pp) in enumerate(S.sway):
        Mm = S.meshes[m]; P = Mm['p'] @ M[:3, :3].T + M[:3, 3]; make_mesh(f'植物_{KNAME[Mm["kind"]]}_{k}', dict(Mm, p=P), where(P))
    print('static', round(time.time() - t0, 1), flush=True)
    # 动画道具：逐帧变换
    for k, (m, Ms) in enumerate(S.rigid):
        Mm = S.meshes[m]; ob = make_mesh(f'道具_{KNAME[Mm["kind"]]}_{k}', Mm, C_a)
        for f in range(frames):
            M4 = np.eye(4); M4[:3, :4] = Ms[f]; ob.matrix_world = Matrix(M4.tolist())
            ob.keyframe_insert('location', frame=f + 1); ob.keyframe_insert('rotation_euler', frame=f + 1)
    print('rigid', round(time.time() - t0, 1), flush=True)
    # 人物：骨架 + 顶点组 + 骨骼四元数关键帧
    people = [('诗人·今夜', F.poet, F.anim['poet'][0], F.B.place), ('诗人·他日', F.poet2, F.anim['poet2'][0], F.X.place_poet), ('君', F.jun, F.anim['jun'][0], F.X.place_jun)]
    for nm, P, Q, place in people:
        rig = P.rig; ad = bpy.data.armatures.new(nm + '_骨架'); ao = bpy.data.objects.new(nm, ad); C_p.objects.link(ao); ao.matrix_world = Matrix(place.tolist())
        bpy.context.view_layer.objects.active = ao; bpy.ops.object.mode_set(mode='EDIT')
        for i, n in enumerate(rig.names):
            eb = ad.edit_bones.new(n); eb.head = Vector(rig.head[i]); eb.tail = Vector(rig.tail[i])
            if np.linalg.norm(rig.tail[i] - rig.head[i]) < 1e-4: eb.tail = Vector(rig.head[i] + [0, 0, .01])
            eb.roll = 0
        for i, n in enumerate(rig.names):
            if rig.parent[i] >= 0: ad.edit_bones[n].parent = ad.edit_bones[rig.names[rig.parent[i]]]
        bpy.ops.object.mode_set(mode='OBJECT')
        # 本作的局部旋转（骨架轴向、绕骨头）→ Blender 四元数通道：q = Qᵀ R Q
        Qrest = {b.name: np.array(b.matrix_local)[:3, :3] for b in ad.bones}
        for p in P.parts:
            nv = len(p['p']); Mm = dict(p=p['p'], f=p['f'], c=np.c_[p['col'], np.zeros(nv)], kind=KIND[p['kind']], uv=None, tex=-1)
            ob = make_mesh(nm + '_' + p['name'], Mm, C_p); ob.parent = ao; ob.matrix_parent_inverse = Matrix.Identity(4)
            mod = ob.modifiers.new('骨架', 'ARMATURE'); mod.object = ao
            groups = {}
            for k in range(4):
                for bi in np.unique(p['bi'][:, k]):
                    n = rig.names[bi]; vg = groups.get(n) or ob.vertex_groups.new(name=n); groups[n] = vg
                    sel = np.where((p['bi'][:, k] == bi) & (p['bw'][:, k] > 0))[0]
                    for w in np.unique(p['bw'][sel, k]):
                        idx = sel[p['bw'][sel, k] == w].tolist(); vg.add(idx, float(w) / 255.0, 'ADD')
        ao.animation_data_create(); act = bpy.data.actions.new(nm + '_动作'); ao.animation_data.action = act
        for i, n in enumerate(rig.names):
            pb = ao.pose.bones[n]; pb.rotation_mode = 'QUATERNION'; Qb = Qrest[n]
            q = Q[:frames, i]  # xyzw
            from scipy.spatial.transform import Rotation as Ro
            R = Ro.from_quat(q).as_matrix(); Rl = np.einsum('ji,fjk,kl->fil', Qb, R, Qb); ql = Ro.from_matrix(Rl).as_quat()
            path = f'pose.bones["{n}"].rotation_quaternion'
            for c, comp in enumerate((3, 0, 1, 2)):
                fc = act.fcurves.new(path, index=c, action_group=n); fc.keyframe_points.add(frames)
                co = np.zeros((frames, 2), 'f4'); co[:, 0] = np.arange(1, frames + 1); co[:, 1] = ql[:, comp]
                fc.keyframe_points.foreach_set('co', co.ravel()); fc.update()
    print('people', round(time.time() - t0, 1), flush=True)
    # 灯：烛光、灯笼、月；烛焰是发光网格
    for k, (typ, Pp) in enumerate(S.lights):
        if typ == 0:
            ld = bpy.data.lights.new(f'灯_{k}', 'POINT'); ld.shadow_soft_size = float(Pp[0, 3]); ld.color = tuple((Pp[:, 4:7].max(0) / max(1e-6, Pp[:, 4:7].max())).tolist())
            lo = bpy.data.objects.new(f'烛光_{k}' if Pp[0, 3] < .05 else f'灯笼_{k}', ld); C_l.objects.link(lo); lo.location = Vector(Pp[0, :3])
            for f in range(0, frames, 2):
                ld.energy = float(Pp[f, 4:7].sum() * 4 * np.pi * 9); ld.keyframe_insert('energy', frame=f + 1)
        elif typ == 2:
            ld = bpy.data.lights.new('月', 'SUN'); ld.angle = .009; ld.color = (.62, .72, 1.0); lo = bpy.data.objects.new('月', ld); C_l.objects.link(lo)
            d = Vector(Pp[0, :3]); lo.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
            for f in range(0, frames, 4): ld.energy = float(Pp[f, 4:7].sum() * 1.2); ld.keyframe_insert('energy', frame=f + 1)
    for k, Pf in enumerate(S.flames):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=1); fo = bpy.context.active_object; fo.name = f'烛焰_{k}'
        for c_ in fo.users_collection: c_.objects.unlink(fo)
        C_l.objects.link(fo); m = bpy.data.materials.new(f'烛焰_{k}'); m.use_nodes = True; e = m.node_tree.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (1, .62, .25, 1)
        m.node_tree.links.new(e.outputs[0], m.node_tree.nodes['Material Output'].inputs['Surface']); fo.data.materials.append(m)
        for f in range(0, frames, 2):
            fo.location = Vector(Pf[f, :3] + [0, 0, Pf[f, 3] * .45]); fo.scale = (Pf[f, 4], Pf[f, 4], Pf[f, 3] * .5)
            e.inputs[1].default_value = float(Pf[f, 5] * 6); fo.keyframe_insert('location', frame=f + 1); fo.keyframe_insert('scale', frame=f + 1); e.inputs[1].keyframe_insert('default_value', frame=f + 1)
    # 世界：雨夜/晴夜的天色
    w = bpy.data.worlds.new('夜'); sc.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']
    for f in range(0, frames, 12):
        bg.inputs[0].default_value = tuple(S.env[f, 4:7].tolist()) + (1,); bg.inputs[0].keyframe_insert('default_value', frame=f + 1)
    # 相机与九个镜头标记
    cd = bpy.data.cameras.new('相机'); co = bpy.data.objects.new('相机', cd); C_c.objects.link(co); sc.camera = co; cd.sensor_width = 36; cd.dof.use_dof = True
    for f in range(frames):
        c = S.cam[f]; pos = Vector(c[:3]); d = Vector(c[3:6]).normalized(); co.location = pos; co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        cd.lens = float(c[9]); cd.dof.focus_distance = float(c[11]); cd.dof.aperture_fstop = float(c[12])
        co.keyframe_insert('location', frame=f + 1); co.keyframe_insert('rotation_euler', frame=f + 1)
        cd.keyframe_insert('lens', frame=f + 1); cd.dof.keyframe_insert('focus_distance', frame=f + 1); cd.dof.keyframe_insert('aperture_fstop', frame=f + 1)
    for name, a, b, _ in fm.SHOTS:
        mk = sc.timeline_markers.new(name, frame=a + 1); mk.camera = co
    # 雨：粒子近似（只在巴山院子上空）
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, -5, 9)); em = bpy.context.active_object; em.name = '雨_发射面'; em.scale = (18, 16, 1)
    for c_ in em.users_collection: c_.objects.unlink(em)
    C_b.objects.link(em); ps = em.modifiers.new('雨', 'PARTICLE_SYSTEM').particle_system; st = ps.settings
    st.count = 60000; st.frame_start = -48; st.frame_end = frames; st.lifetime = 40; st.normal_factor = 0; st.object_align_factor[2] = -7; st.render_type = 'LINE' if hasattr(st, 'render_type') else st.render_type
    em.show_instancer_for_render = False
    # 声音
    if wav and os.path.exists(wav):
        sc.sequence_editor_create(); st = sc.sequence_editor.sequences.new_sound('声音', wav, 1, 1); st.sound.name = '夜雨寄北_声'; st.sound.pack()
    # 文本：读我、脚本与渲染器源码
    readme = bpy.data.texts.new('00_读我.md'); readme.write(open(os.path.join(HERE, '..', 'notes', 'blend_readme.md'), encoding='utf-8').read() if os.path.exists(os.path.join(HERE, '..', 'notes', 'blend_readme.md')) else '夜雨寄北')
    for p in sorted(glob.glob(os.path.join(HERE, '*.py')) + glob.glob(os.path.join(HERE, 'render', '*.*')) + [os.path.join(HERE, 'compile.sh'), os.path.join(HERE, 'setup.sh')]):
        t = bpy.data.texts.new(os.path.relpath(p, HERE)); t.write(open(p, encoding='utf-8').read())
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
    print('saved', out, round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else fm.N)
