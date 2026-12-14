import sys, time, numpy as np
sys.path.insert(0,'/home/claude/yeyu-jibei/src'); sys.path.insert(0,'/home/claude/work')
from sdf import *
from sdf import cyl; from person import Person, cached, uvsphere; from rig import skin, axis_angle
from scenefile import SceneOut; import props as pr; from pose import *; from look import quadgrid
t=time.time()
poet=Person(dict(name='poet',age=50,skin=(194,148,118),robe=(178,166,144),collar=(150,138,118),belt=(46,34,28),seed=3))
rig=poet.rig
# ---------------- 姿态：写字
loc={}
loc['spine']=axis_angle([1,0,0],.1); loc['chest']=axis_angle([1,0,0],.06)
loc['neck']=axis_angle([1,0,0],.22); loc['head']=axis_angle([1,0,0],.26)@axis_angle([0,0,1],.06)
fk=lambda l: rig.fk(l)
DESK=.33
arm_ik(poet,'R',loc,(-.075,-.39,.468),(-1,.3,-.4),fk)
M=fk(loc); bf=rig.idx('fore.R')
X=np.array([.45,-.55,-.7]); X/=np.linalg.norm(X); Z=np.array([-.6,.25,.35]); Z-=X*(Z@X); Z/=np.linalg.norm(Z); Y=np.cross(Z,X)
hand_pose(poet,'R',loc,M[bf][:3,:3],np.stack([X,Y,Z],1))
curl(poet,'R',loc,GRIPS['brush'],thumb=(.45,.35,.25))
arm_ik(poet,'L',loc,(.17,-.36,.375),(1,.2,-.5),fk)
M=fk(loc); bf=rig.idx('fore.L')
X=np.array([-.25,-.95,-.12]); X/=np.linalg.norm(X); Z=np.array([0,0,1.]); Z-=X*(Z@X); Z/=np.linalg.norm(Z); Y=np.cross(Z,X)
hand_pose(poet,'L',loc,M[bf][:3,:3],np.stack([X,Y,Z],1))
curl(poet,'L',loc,GRIPS['flat'],thumb=(.1,.05,0))
M=fk(loc)
# 笔：取拇指尖、食指尖、中指尖的平均作握点
def tip(fn): b=rig.idx(f'{fn}3.R'); return M[b][:3,:3]@rig.tail[b]+M[b][:3,3]
g=(tip('thumb')+tip('index')+tip('middle'))/3
print('grip',g)
views=[((.1,-1.85,1.0),(0,-.15,.66)),((-1.45,-.3,.9),(0,-.2,.62)),((.75,.75,1.2),(0,-.25,.6)),((-1.2,-1.5,1.1),(0,-.2,.6)),((.18,-.95,.62),(-.04,-.42,.42)),((.55,-.85,.55),(.27,-.5,.58))]
F=len(views); S=SceneOut(F)
A=np.tile(M[None],(F,1,1,1)); arm=S.armature(A)
for p in poet.parts:
    m=S.mesh(p['p'],p['f'],p['n'],p['col'],p['kind'],aux=p['aux'],bones=p['bi'],weights=p['bw']); S.skinned(m,arm)
# ---------------- 器物
deskc=np.array([0,-.5,0])
v,f,n=cached(('desk',pr.V_),lambda: mesh(pr.desk(deskc),(-.5,-.76,-.01),(.5,-.24,.34),.003))
S.static(S.mesh(v,f,n,(34,20,16),'lacquer'))
cs=np.array([.27,-.55,DESK])
v,f,n=pr.candlestick(cs); S.static(S.mesh(v,f,n,(226,224,214),'glaze'))
cb=cs+[0,0,.196]; ch=.07
v,f,n=cached(('candle',pr.V_),lambda: mesh(pr.candle(cb,ch),cb-[.02,.02,.002],cb+[.02,.02,ch+.006],.0005))
S.static(S.mesh(v,f,n,(232,206,150),'wax'))
(wv,wf,wn),wtip=cached(('wick',pr.V_),lambda: pr.wick(cb+[0,0,ch-.003],.02,.7,.0024))
S.static(S.mesh(wv,wf,wn,(18,14,12),'wick'))
v,f,n=cached(('ink',pr.V_),lambda: mesh(pr.inkstone((-.25,-.6,DESK),.25),(-.35,-.72,DESK-.002),(-.15,-.48,DESK+.05),.0008))
S.static(S.mesh(v,f,n,(48,46,44),'stone'))
tex=S.texture(pr.letter_texture(['君問歸期未有期','巴山夜雨漲秋池','何當共剪西窗燭','卻話巴山夜雨時'],reveal=.62))
pw,ph=.40,.27; pc=np.array([-.02,-.47,DESK+.0006])
I,J=np.meshgrid(np.linspace(0,1,41),np.linspace(0,1,28),indexing='ij'); P=np.stack([pc[0]-pw/2+I*pw,pc[1]-ph/2+J*ph,np.full_like(I,pc[2])+.0015*np.sin(I*3)*J],-1).reshape(-1,3)
a=(np.arange(40)[:,None]*28+np.arange(27)[None,:]).ravel(); Fp=np.concatenate([np.stack([a,a+28,a+1],1),np.stack([a+1,a+28,a+29],1)])
uv=np.stack([1-I.ravel(),J.ravel()],-1)
# 贴图竖排：u 沿纸宽（右→左），v 沿纸高（下→上）— 纸的长边沿 x
S.static(S.mesh(P,Fp,np.tile([0,0,1],(len(P),1)),(255,255,255),'letter',uv=np.stack([1-I.ravel(),1-J.ravel()],-1),tex=tex))
for (v,f,n,c,k) in pr.brush():
    # 竖直，笔尖落在握点正下方的纸上
    M4=np.eye(4); M4[:3,3]=(g[0],g[1],DESK+.0012)
    S.static(S.mesh(v,f,n,c,k),M4)
# 席与地
S.static(quadgrid(S,(-2.5,-2.5,0),(5,0,0),(0,5,0),100,100,(98,72,50),'wood'))
I,J=np.meshgrid(np.linspace(-.9,.9,181),np.linspace(-1.0,.55,156),indexing='ij'); P=np.stack([I,J,np.full_like(I,.004)],-1).reshape(-1,3)
nI,nJ=I.shape; a=(np.arange(nI-1)[:,None]*nJ+np.arange(nJ-1)[None,:]).ravel(); Fm=np.concatenate([np.stack([a,a+nJ,a+1],1),np.stack([a+1,a+nJ,a+nJ+1],1)])
S.static(S.mesh(P,Fm,np.tile([0,0,1],(len(P),1)),pr.mat_colors(P),'mat'))
WALL=(196,186,166)
S.static(quadgrid(S,(-1.6,.95,0),(0,0,2.6),(3.0,0,0),40,26,WALL,'plaster'))
S.static(quadgrid(S,(1.4,-2.0,0),(0,2.95,0),(0,0,2.6),40,26,WALL,'plaster'))
S.static(quadgrid(S,(-1.6,-2.0,0),(0,0,2.6),(0,2.95,0),40,26,WALL,'plaster'))
S.static(quadgrid(S,(1.4,-2.0,0),(0,0,2.6),(-3.0,0,0),40,26,WALL,'plaster'))
S.static(quadgrid(S,(-1.6,-2.0,2.6),(3.0,0,0),(0,2.95,0),30,30,(120,90,62),'wood'))
# 柱与额枋
for x in (-1.55,1.35):
    for y in (-1.95,.9):
        v,f,n=cached(('post',x,y),lambda x=x,y=y: mesh(cyl((x,y,1.3),.09,1.3,rad=.01),(x-.1,y-.1,-.01),(x+.1,y+.1,2.61),.01)); S.static(S.mesh(v,f,n,(92,62,42),'wood'))
# ---------------- 光
flame_base=wtip+[0,0,.001]
L=np.zeros((F,16)); L[:,:3]=flame_base+[0,0,.016]; L[:,3]=.007; L[:,4:7]=np.array([1,.58,.26])*.22; L[:,8]=0
S.light(0,L)
fl=np.zeros((F,16)); fl[:,:3]=flame_base; fl[:,3]=.036; fl[:,4]=.0062; fl[:,5]=4.0; fl[:,8]=.8; fl[:,9]=1.0; S.flame(fl)
S.env[:,4:7]=(.0015,.002,.0035); S.env[:,16:19]=(.0015,.002,.0035); S.env[:,19]=float(sys.argv[2]) if len(sys.argv)>2 else 1.6; S.env[:,15]=.25
for i,(pos,tgt) in enumerate(views):
    pos=np.array(pos,float); tgt=np.array(tgt,float); d=tgt-pos
    S.cam[i,:3]=pos; S.cam[i,3:6]=d; S.cam[i,6:9]=(0,0,1); S.cam[i,9]=50 if i<4 else 60; S.cam[i,10]=36; S.cam[i,11]=np.linalg.norm(d); S.cam[i,12]=8 if i<4 else 2.8; S.cam[i,13]=i
S.write(sys.argv[1]); print('written',round(time.time()-t,1))
