# 夜雨寄北 | 显式网格的小工具：盒、柱、扫掠、网格面，按材质归并。建筑和植物用它。
import numpy as np

class Kit:
    def __init__(self):
        self.parts = {}   # (kind, name) -> lists
    def _get(self, kind, name):
        k = (kind, name)
        if k not in self.parts: self.parts[k] = dict(p=[], f=[], n=[], c=[], aux=[], off=0)
        return self.parts[k]
    def add(self, kind, P, F, N, col, aux=0, name=''):
        d = self._get(kind, name); P = np.asarray(P, float); F = np.asarray(F, int); N = np.asarray(N, float)
        col = np.asarray(col, float)
        if col.ndim == 1: col = np.tile(col, (len(P), 1))
        aux = np.broadcast_to(np.asarray(aux, float), (len(P),))
        d['p'].append(P); d['n'].append(N); d['c'].append(col); d['aux'].append(np.array(aux)); d['f'].append(F + d['off']); d['off'] += len(P)
    def box(self, c, half, R=None, col=(128, 128, 128), kind='wood', aux=0, name='', jitter=0.0, rng=None):
        c = np.asarray(c, float); h = np.asarray(half, float); R = np.eye(3) if R is None else np.asarray(R, float)
        P = []; N = []; F = []
        for ax in range(3):
            for s in (-1, 1):
                n = np.zeros(3); n[ax] = s; u = np.zeros(3); u[(ax + 1) % 3] = 1; v = np.cross(n, u)
                base = len(P)
                for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    q = n * h + u * a * h + v * b * h
                    P.append(c + R @ q); N.append(R @ n)
                F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        col = np.asarray(col, float)
        if rng is not None and jitter > 0: col = np.clip(col * (1 + rng.normal(0, jitter)), 0, 255)
        self.add(kind, P, F, N, col, aux, name)
    def cyl(self, a, b, r, seg=16, col=(128, 128, 128), kind='wood', aux=0, name='', r2=None, caps=True):
        a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L = np.linalg.norm(d); d = d / L; r2 = r if r2 is None else r2
        e1 = np.cross(d, [0, 0, 1.]) if abs(d[2]) < .9 else np.cross(d, [1, 0, 0.]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        ang = np.linspace(0, 2 * np.pi, seg, endpoint=False); ring = np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), e2)
        slope = (r - r2) / L; nn = ring + d * slope; nn /= np.linalg.norm(nn, axis=1, keepdims=True)
        P = np.concatenate([a + ring * r, b + ring * r2]); N = np.concatenate([nn, nn]); F = []
        for i in range(seg):
            j = (i + 1) % seg; F += [(i, j, seg + i), (j, seg + j, seg + i)]
        self.add(kind, P, F, N, col, aux, name)
        if caps:
            for c0, rr, s in ((a, r, -1), (b, r2, 1)):
                P2 = np.concatenate([[c0], c0 + ring * rr]); N2 = np.tile(d * s, (seg + 1, 1)); F2 = [(0, 1 + (i + 1) % seg, 1 + i) if s < 0 else (0, 1 + i, 1 + (i + 1) % seg) for i in range(seg)]
                self.add(kind, P2, F2, N2, col, aux, name)
    def sweep(self, path, prof_fn, col, kind, aux=0, name='', up=(0, 0, 1), closed=False):
        """沿路径扫掠截面。prof_fn(i, t) 返回截面点 (M,2)（在 (side, normal) 平面里）。"""
        path = np.asarray(path, float); n = len(path); P = []; N = []
        prof0 = np.asarray(prof_fn(0, 0.0)); m = len(prof0)
        for i in range(n):
            t = path[min(i + 1, n - 1)] - path[max(i - 1, 0)]; t /= np.linalg.norm(t)
            side = np.cross(t, up); side /= np.linalg.norm(side); nrm = np.cross(side, t)
            pr = np.asarray(prof_fn(i, i / (n - 1)))
            for k in range(m):
                P.append(path[i] + side * pr[k, 0] + nrm * pr[k, 1])
                kk = (k + 1) % m if closed else min(k + 1, m - 1); kp = (k - 1) % m if closed else max(k - 1, 0)
                tg = pr[kk] - pr[kp]; nn = np.array([tg[1], -tg[0]]); nn /= np.linalg.norm(nn) + 1e-12
                N.append(side * nn[0] + nrm * nn[1])
        F = []
        for i in range(n - 1):
            for k in range(m if closed else m - 1):
                a = i * m + k; b = i * m + (k + 1) % m; F += [(a, b, a + m), (b, b + m, a + m)]
        self.add(kind, P, F, N, col, aux, name)
    def grid(self, fn, nu, nv, col_fn, kind, aux=0, name=''):
        """参数曲面：fn(u,v) -> (N,3)，u,v∈[0,1]。法线由差分求。"""
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij')
        P = fn(u.ravel(), v.ravel()); e = 1e-4
        du = (fn(np.clip(u.ravel() + e, 0, 1), v.ravel()) - fn(np.clip(u.ravel() - e, 0, 1), v.ravel()))
        dv = (fn(u.ravel(), np.clip(v.ravel() + e, 0, 1)) - fn(u.ravel(), np.clip(v.ravel() - e, 0, 1)))
        N = np.cross(du, dv); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        a = (np.arange(nu - 1)[:, None] * nv + np.arange(nv - 1)[None, :]).ravel()
        F = np.concatenate([np.stack([a, a + nv, a + 1], 1), np.stack([a + 1, a + nv, a + nv + 1], 1)])
        col = col_fn(P) if callable(col_fn) else col_fn
        self.add(kind, P, F, N, col, aux(P) if callable(aux) else aux, name)
    def emit(self, S, transform=None, split=None):
        """写进 SceneOut，返回 [(mesh_id, kind, name)]。"""
        out = []
        for (kind, name), d in self.parts.items():
            if not d['p']: continue
            P = np.concatenate(d['p']); F = np.concatenate(d['f']); N = np.concatenate(d['n']); C = np.concatenate(d['c']); X = np.concatenate(d['aux'])
            m = S.mesh(P, F, N, C, kind, aux=X); S.static(m) if transform is None else S.static(m, transform); out.append((m, kind, name))
        return out
    def arrays(self):
        res = {}
        for (kind, name), d in self.parts.items():
            if not d['p']: continue
            res[(kind, name)] = (np.concatenate(d['p']), np.concatenate(d['f']), np.concatenate(d['n']), np.concatenate(d['c']), np.concatenate(d['aux']))
        return res
