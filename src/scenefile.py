# 夜雨寄北 | scene.bin 写出器。格式见 render/yeyu.cpp 的 load()，小端。
import struct, numpy as np

KIND = dict(earth=0, stone=1, wood=2, plaster=3, tile=4, window=5, skin=6, cloth=7, silk=8, gauze=9,
            leaf=10, water=11, glaze=12, iron=13, bronze=14, wax=15, eye=16, letter=17, ink=18, lacquer=19,
            mat=20, bamboo=21, wick=22, bark=23, moss=24, glow=25, hair=26, lotus=27, cornea=28)

class SceneOut:
    def __init__(self, frames):
        self.F = frames; self.meshes = []; self.tex = []; self.stat = []; self.rigid = []; self.arms = []; self.skins = []
        self.lights = []; self.cam = np.zeros((frames, 16), 'f4'); self.env = np.zeros((frames, 32), 'f4'); self.flames = []
        self.sway = []
    def mesh(self, p, f, n, col, kind, aux=None, uv=None, tex=-1, bones=None, weights=None):
        p = np.ascontiguousarray(p, 'f4').reshape(-1, 3); n = np.ascontiguousarray(n, 'f4').reshape(-1, 3)
        f = np.ascontiguousarray(f, 'u4').reshape(-1, 3); nv = len(p)
        c = np.asarray(col, 'f4')
        if c.ndim == 1: c = np.broadcast_to(c, (nv, 3))
        c4 = np.zeros((nv, 4), 'u1'); c4[:, :3] = np.clip(c, 0, 255).astype('u1')
        if aux is not None: c4[:, 3] = np.clip(np.broadcast_to(np.asarray(aux, 'f4'), (nv,)), 0, 255).astype('u1')
        k = KIND[kind] if isinstance(kind, str) else kind
        if bones is not None: assert np.asarray(bones).shape == (nv, 4) and np.asarray(weights).shape == (nv, 4), 'bones must be (nv,4)'
        self.meshes.append(dict(p=p, n=n, f=f, c=c4, kind=k, uv=None if uv is None else np.ascontiguousarray(uv, 'f4'), tex=tex,
                                bi=None if bones is None else np.ascontiguousarray(bones, 'u1'), bw=None if weights is None else np.ascontiguousarray(weights, 'u1')))
        return len(self.meshes) - 1
    def texture(self, img):
        img = np.ascontiguousarray(img, 'u1'); self.tex.append(img); return len(self.tex) - 1
    def static(self, m, M=np.eye(4)): self.stat.append((m, np.asarray(M, 'f4')[:3, :4].copy()))
    def anim(self, m, Ms): self.rigid.append((m, np.asarray(Ms, 'f4')[:, :3, :4].copy()))
    def armature(self, mats): self.arms.append(np.asarray(mats, 'f4')[:, :, :3, :4].copy()); return len(self.arms) - 1
    def skinned(self, m, arm): self.skins.append((m, arm))
    def light(self, typ, params): self.lights.append((typ, np.asarray(params, 'f4').reshape(self.F, 16)))
    def flame(self, params): self.flames.append(np.asarray(params, 'f4').reshape(self.F, 16))
    def swaying(self, m, M, params):
        """植物：静止网格加逐顶点摆动（aux 通道是摆幅权重），params=16 个浮点（锚点、风、刚度）。"""
        self.sway.append((m, np.asarray(M, 'f4')[:3, :4].copy(), np.asarray(params, 'f4').reshape(16)))
    def write(self, path):
        with open(path, 'wb') as o:
            o.write(b'YYJB'); o.write(struct.pack('<II', 2, self.F))
            o.write(struct.pack('<I', len(self.tex)))
            for t in self.tex: o.write(struct.pack('<II', t.shape[1], t.shape[0])); o.write(t.tobytes())
            o.write(struct.pack('<I', len(self.meshes)))
            for m in self.meshes:
                fl = (1 if m['uv'] is not None else 0) | (2 if m['bi'] is not None else 0)
                o.write(struct.pack('<IIIIi', len(m['p']), len(m['f']), m['kind'], fl, m['tex']))
                o.write(m['p'].tobytes()); o.write(m['n'].tobytes()); o.write(m['c'].tobytes())
                if m['uv'] is not None: o.write(m['uv'].tobytes())
                o.write(m['f'].tobytes())
                if m['bi'] is not None: o.write(m['bi'].tobytes()); o.write(m['bw'].tobytes())
            o.write(struct.pack('<I', len(self.stat)))
            for m, M in self.stat: o.write(struct.pack('<I', m)); o.write(M.tobytes())
            o.write(struct.pack('<I', len(self.sway)))
            for m, M, P in self.sway: o.write(struct.pack('<I', m)); o.write(M.tobytes()); o.write(P.tobytes())
            o.write(struct.pack('<I', len(self.rigid)))
            for m, Ms in self.rigid: o.write(struct.pack('<I', m)); o.write(Ms.tobytes())
            o.write(struct.pack('<I', len(self.arms)))
            for a in self.arms: o.write(struct.pack('<I', a.shape[1])); o.write(a.tobytes())
            o.write(struct.pack('<I', len(self.skins)))
            for m, a in self.skins: o.write(struct.pack('<II', m, a))
            o.write(struct.pack('<I', len(self.lights)))
            for t, P in self.lights: o.write(struct.pack('<I', t)); o.write(P.tobytes())
            o.write(struct.pack('<I', len(self.flames)))
            for P in self.flames: o.write(P.tobytes())
            o.write(self.cam.tobytes()); o.write(self.env.tobytes())
