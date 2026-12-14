# 夜雨寄北 | 骨架、蒙皮权重、正向运动学、两节 IK。
# 约定：骨骼局部旋转 R_b 以静止姿态的骨骼头为轴心、在骨架空间的轴向里表示；
# 姿态矩阵 M_b = M_parent · T(h_b) · R_b · T(-h_b)，蒙皮矩阵就是 M_b（静止时为单位阵）。
# 换成 Blender 的四元数通道：q_b = Q_bᵀ R_b Q_b（Q_b 为骨骼静止朝向），见 blend.py。
import numpy as np

def axis_angle(axis, ang):
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-12); c, s = np.cos(ang), np.sin(ang); x, y, z = a
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])

def frame_rot(u0, v0, u1, v1):
    """把正交基 (u0, v0) 转到 (u1, v1) 的旋转。"""
    def F(u, v):
        u = u / np.linalg.norm(u); v = v - u * (v @ u); v = v / np.linalg.norm(v); return np.stack([u, v, np.cross(u, v)], 1)
    return F(u1, v1) @ F(u0, v0).T

def slerp_m(R0, R1, t):
    from scipy.spatial.transform import Rotation as Ro, Slerp
    r = Ro.from_matrix([R0, R1]); return Slerp([0, 1], r)([t]).as_matrix()[0]

class Rig:
    def __init__(self):
        self.names = []; self.parent = []; self.head = []; self.tail = []; self.roll_up = []
    def add(self, name, parent, head, tail, up=(0, 0, 1)):
        self.names.append(name); self.parent.append(-1 if parent is None else self.names.index(parent))
        self.head.append(np.asarray(head, float)); self.tail.append(np.asarray(tail, float)); self.roll_up.append(np.asarray(up, float))
        return len(self.names) - 1
    def idx(self, n): return self.names.index(n)
    def fk(self, local):
        """local: {名: 3x3}；返回 (nb,4,4) 骨架空间姿态矩阵。"""
        nb = len(self.names); M = np.zeros((nb, 4, 4))
        for b in range(nb):
            R = local.get(self.names[b], np.eye(3)); h = self.head[b]
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = h - R @ h
            M[b] = T if self.parent[b] < 0 else M[self.parent[b]] @ T
        return M
    def world_rot(self, M, b): return M[b][:3, :3]

def seg_dist(P, a, b):
    ab = b - a; t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1); return np.linalg.norm(P - (a + t[:, None] * ab), axis=1), t

def weights(P, rig, bones, power=4.0, falloff=None, extra=None):
    """按到骨段的距离给权重，只在 bones 列表里选；返回 (N,4) 索引与 (N,4) 0–255 权重。
    extra: 可选 (N, len(bones)) 的乘子，用来做区域限制。"""
    W = np.zeros((len(P), len(bones)))
    for j, n in enumerate(bones):
        b = rig.idx(n); d, _ = seg_dist(P, rig.head[b], rig.tail[b])
        W[:, j] = 1.0 / (d ** power + 1e-12)
    if extra is not None: W = W * extra
    W = W / W.sum(1, keepdims=True)
    if W.shape[1] < 4: W = np.concatenate([W, np.zeros((len(W), 4 - W.shape[1]))], 1); bones = list(bones) + [bones[0]] * (4 - len(bones))
    top = np.argsort(-W, axis=1)[:, :4]; tw = np.take_along_axis(W, top, 1); tw = tw / tw.sum(1, keepdims=True)
    idx = np.array([rig.idx(n) for n in bones])[top]
    q = np.round(tw * 255).astype(int); q[:, 0] += 255 - q.sum(1)
    return idx.astype('u1'), np.clip(q, 0, 255).astype('u1')

def fixed(P, rig, name):
    n = len(P); i = np.zeros((n, 4), 'u1'); w = np.zeros((n, 4), 'u1'); i[:, 0] = rig.idx(name); w[:, 0] = 255; return i, w

def blend2(P, rig, a, b, t):
    """两骨线性混合，t 为 b 的权重 (N,)。"""
    n = len(P); i = np.zeros((n, 4), 'u1'); w = np.zeros((n, 4), 'u1'); i[:, 0] = rig.idx(a); i[:, 1] = rig.idx(b)
    tb = np.clip(np.round(np.asarray(t) * 255), 0, 255).astype(int); w[:, 1] = tb; w[:, 0] = 255 - tb; return i, w

def skin(P, N, bi, bw, M):
    w = bw.astype(float) / 255.0; out = np.zeros_like(P, dtype=float); on = np.zeros_like(P, dtype=float)
    for k in range(4):
        Mk = M[bi[:, k]]; out += w[:, k:k + 1] * (np.einsum('nij,nj->ni', Mk[:, :3, :3], P) + Mk[:, :3, 3]); on += w[:, k:k + 1] * np.einsum('nij,nj->ni', Mk[:, :3, :3], N)
    return out, on / np.linalg.norm(on, axis=1, keepdims=True)

def two_bone(S, E0, W0, target, pole):
    """两节 IK：肩 S、肘 E0、腕 W0（静止），目标腕位置 target，肘朝 pole 方向。返回 (上臂旋转, 前臂旋转[骨架轴向、相对上臂之后])。"""
    l1 = np.linalg.norm(E0 - S); l2 = np.linalg.norm(W0 - E0); d = target - S; L = np.linalg.norm(d)
    L = np.clip(L, abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4); dn = d / np.linalg.norm(d)
    a = np.arccos(np.clip((l1 * l1 + L * L - l2 * l2) / (2 * l1 * L), -1, 1))
    pv = pole - dn * (pole @ dn); pv = pv / np.linalg.norm(pv)
    E = S + (dn * np.cos(a) + pv * np.sin(a)) * l1; Wt = S + dn * L
    # 上臂：静止的 (肘方向, 前臂方向在垂面的分量) → 新的
    u0 = E0 - S; v0 = W0 - E0; u1 = E - S; v1 = Wt - E
    R1 = frame_rot(u0, v0 if np.linalg.norm(np.cross(u0, v0)) > 1e-6 else np.array([0, 0, 1.]), u1, v1 if np.linalg.norm(np.cross(u1, v1)) > 1e-6 else np.array([0, 0, 1.]))
    # 前臂：在上臂旋转之后，把 R1·v0 转到 v1，绕肘
    a1 = R1 @ v0; ax = np.cross(a1, v1); s = np.linalg.norm(ax); c = a1 @ v1 / (np.linalg.norm(a1) * np.linalg.norm(v1))
    R2w = np.eye(3) if s < 1e-9 else axis_angle(ax, np.arctan2(s / (np.linalg.norm(a1) * np.linalg.norm(v1)), c))
    # R2 在骨架轴向里表示、作用于静止几何：M_fore = M_up · T(E0) R2 T(-E0) → 世界旋转 R1·R2 = R2w·R1 → R2 = R1ᵀ R2w R1
    R2 = R1.T @ R2w @ R1
    return R1, R2, E, Wt
