# 夜雨寄北 | 姿态工具：手的朝向、手指屈曲、执笔/执剪的手形、视线
import numpy as np
from rig import axis_angle, two_bone, frame_rot

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')

def hand_pose(person, nm, local, M_fore_world_rot, D):
    """让手掌达到世界朝向 D（3x3，列为手的 X 指向、Y 拇指侧、Z 手背法线）。"""
    Hm = person.Hm[nm][:3, :3]
    local['hand.' + nm] = M_fore_world_rot.T @ D @ Hm.T

def curl(person, nm, local, amounts, thumb=(0.3, 0.2, 0.1), thumb_axis=(.25, -.35, 1.0)):
    """amounts: {指: (近节, 中节, 远节) 弧度}。屈曲绕手的侧轴 Y（静止朝向）。"""
    Hm = person.Hm[nm][:3, :3]; ax = Hm @ np.array([0, 1., 0])
    for fn, a in amounts.items():
        for k in range(3): local[f'{fn}{k + 1}.{nm}'] = axis_angle(ax, a[k])
    tax = Hm @ np.array(thumb_axis); tax /= np.linalg.norm(tax)
    for k in range(3): local[f'thumb{k + 1}.{nm}'] = axis_angle(tax, -thumb[k] if nm == 'R' else thumb[k])

GRIPS = {
    'relax': {'index': (.15, .2, .1), 'middle': (.2, .25, .12), 'ring': (.25, .3, .15), 'pinky': (.3, .35, .2)},
    'brush': {'index': (.55, .75, .35), 'middle': (.7, .85, .45), 'ring': (1.15, 1.2, .7), 'pinky': (1.25, 1.25, .75)},
    'pinch': {'index': (.6, .9, .4), 'middle': (.75, 1.0, .5), 'ring': (1.1, 1.2, .7), 'pinky': (1.2, 1.25, .75)},
    'flat': {'index': (.05, .08, .05), 'middle': (.05, .08, .05), 'ring': (.08, .1, .06), 'pinky': (.1, .12, .08)},
    'rest': {'index': (.35, .45, .25), 'middle': (.4, .5, .3), 'ring': (.5, .55, .3), 'pinky': (.55, .6, .35)},
}

def arm_ik(person, nm, local, wrist_target, pole, Mpose_fn):
    """两节 IK 把腕放到 wrist_target。Mpose_fn() 返回当前 FK（用来取胸、锁骨之后的肩位置）。"""
    rig = person.rig; L = person.L
    M = Mpose_fn(local)
    bu = rig.idx('upper.' + nm); bf = rig.idx('fore.' + nm)
    S = M[bu][:3, :3] @ rig.head[bu] + M[bu][:3, 3]
    # 在当前父骨（锁骨）变换下的静止肘、腕
    Mp = M[rig.parent[bu]]
    E0 = Mp[:3, :3] @ rig.head[bf] + Mp[:3, 3]; W0 = Mp[:3, :3] @ rig.tail[bf] + Mp[:3, 3]
    R1w, R2w_rel, E, Wt = two_bone(S, E0, W0, np.asarray(wrist_target, float), np.asarray(pole, float))
    # 把世界里的旋转换成父骨坐标下的局部旋转（父骨世界旋转 Rp）
    Rp = Mp[:3, :3]
    local['upper.' + nm] = Rp.T @ R1w @ Rp
    local['fore.' + nm] = Rp.T @ R2w_rel @ Rp
    return E, Wt

def look_at_rot(fwd_rest, up_rest, fwd, up=(0, 0, 1)):
    return frame_rot(np.asarray(fwd_rest, float), np.asarray(up_rest, float), np.asarray(fwd, float), np.asarray(up, float))

def pose_writing(person, lean=.1, head=.26, desk=.33):
    """写字：身体前倾，低头看纸；右手执笔落在纸上，左手按纸。返回 (局部旋转, 姿态矩阵, 握笔点)。"""
    rig = person.rig; loc = {}
    loc['spine'] = axis_angle([1, 0, 0], lean); loc['chest'] = axis_angle([1, 0, 0], .06)
    loc['neck'] = axis_angle([1, 0, 0], .22); loc['head'] = axis_angle([1, 0, 0], head) @ axis_angle([0, 0, 1], .06)
    fk = lambda l: rig.fk(l)
    arm_ik(person, 'R', loc, (-.075, -.39, .468), (-1, .3, -.4), fk)
    M = fk(loc); bf = rig.idx('fore.R')
    X = np.array([.45, -.55, -.7]); X /= np.linalg.norm(X); Z = np.array([-.6, .25, .35]); Z -= X * (Z @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
    hand_pose(person, 'R', loc, M[bf][:3, :3], np.stack([X, Y, Z], 1))
    curl(person, 'R', loc, GRIPS['brush'], thumb=(.45, .35, .25))
    arm_ik(person, 'L', loc, (.17, -.36, .375), (1, .2, -.5), fk)
    M = fk(loc); bf = rig.idx('fore.L')
    X = np.array([-.25, -.95, -.12]); X /= np.linalg.norm(X); Z = np.array([0, 0, 1.]); Z -= X * (Z @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
    hand_pose(person, 'L', loc, M[bf][:3, :3], np.stack([X, Y, Z], 1))
    curl(person, 'L', loc, GRIPS['flat'], thumb=(.1, .05, 0))
    M = fk(loc)
    def tip(fn): b = rig.idx(f'{fn}3.R'); return M[b][:3, :3] @ rig.tail[b] + M[b][:3, 3]
    g = (tip('thumb') + tip('index') + tip('middle')) / 3
    return loc, M, g

def pose_seated(person, head=(0, 0, 0), lean=0.02, hands='lap'):
    """端坐：双手放在大腿上（或一手抬起作手势）。head=(低头, 转头, 侧倾) 弧度。"""
    rig = person.rig; loc = {}
    loc['spine'] = axis_angle([1, 0, 0], lean); loc['neck'] = axis_angle([1, 0, 0], head[0] * .4)
    loc['head'] = axis_angle([1, 0, 0], head[0] * .6) @ axis_angle([0, 0, 1], head[1]) @ axis_angle([0, 1, 0], head[2])
    fk = lambda l: rig.fk(l)
    for nm, sx in (('R', -1), ('L', 1)):
        arm_ik(person, nm, loc, (sx * .13, -.25, .285), (sx * 1, .3, -.3), fk)
        M = fk(loc); bf = rig.idx('fore.' + nm)
        X = np.array([-sx * .25, -.95, -.25]); X /= np.linalg.norm(X); Z = np.array([0, 0, 1.]); Z -= X * (Z @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
        hand_pose(person, nm, loc, M[bf][:3, :3], np.stack([X, Y, Z], 1)); curl(person, nm, loc, GRIPS['rest'], thumb=(.15, .1, .05))
    return loc, fk(loc)

def pose_trim(person, target, head=(.25, 0, 0)):
    """剪烛：右手持交股剪伸向烛芯 target（人物局部坐标），左手扶着右袖。返回 (局部旋转, 姿态, 右手握点)。"""
    rig = person.rig; loc = {}
    loc['spine'] = axis_angle([1, 0, 0], .16); loc['chest'] = axis_angle([1, 0, 0], .06)
    loc['neck'] = axis_angle([1, 0, 0], head[0] * .4); loc['head'] = axis_angle([1, 0, 0], head[0] * .6) @ axis_angle([0, 0, 1], head[1])
    fk = lambda l: rig.fk(l)
    t = np.asarray(target, float)
    arm_ik(person, 'R', loc, t + [-.03, .17, -.03], (-1, .1, -.6), fk)
    M = fk(loc); bf = rig.idx('fore.R')
    X = np.array([.25, -.95, .05]); X /= np.linalg.norm(X); Z = np.array([-.85, 0, .5]); Z -= X * (Z @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
    hand_pose(person, 'R', loc, M[bf][:3, :3], np.stack([X, Y, Z], 1)); curl(person, 'R', loc, GRIPS['pinch'], thumb=(.5, .4, .3))
    arm_ik(person, 'L', loc, (-.02, -.2, .42), (1, .2, -.4), fk)
    M = fk(loc); bf = rig.idx('fore.L')
    X = np.array([-.9, -.3, -.1]); X /= np.linalg.norm(X); Z = np.array([0, 0, 1.]); Z -= X * (Z @ X); Z /= np.linalg.norm(Z); Y = np.cross(Z, X)
    hand_pose(person, 'L', loc, M[bf][:3, :3], np.stack([X, Y, Z], 1)); curl(person, 'L', loc, GRIPS['rest'], thumb=(.2, .1, .05))
    M = fk(loc)
    def tip(fn): b = rig.idx(f'{fn}3.R'); return M[b][:3, :3] @ rig.tail[b] + M[b][:3, 3]
    g = (tip('thumb') + tip('index') + tip('middle')) / 3
    return loc, M, g
