import sys, time, numpy as np
sys.path.insert(0,'/home/claude/yeyu-jibei/src')
from scenefile import SceneOut; from person import Person; import pose as po, props as pr, stage_bashan as sb, yard as st
t=time.time()
views=[((3.9,-7.4,1.25),(2.1,-2.2,1.5),35,5.6),((-1.0,-9.9,.45),(-1.0,-5.4,.0),28,8),((3.35,-5.0,1.55),(2.6,-3.6,1.55),50,2.8),((40,-150,38),(2,-6,4),45,16),
       ((1.2,-1.6,1.25),(2.3,-1.25,.75),35,4)]
F=len(views); S=SceneOut(F)
B=sb.Bashan(S)
print('stage',round(time.time()-t,1))
poet=Person(dict(name='poet',age=50,skin=(194,148,118),robe=(178,166,144),collar=(150,138,118),belt=(46,34,28),seed=3))
loc,M,g=po.pose_writing(poet)
T=B.place; arm=S.armature(np.tile((T@M)[None],(F,1,1,1)))
for p in poet.parts:
    m=S.mesh(p['p'],p['f'],p['n'],p['col'],p['kind'],aux=p['aux'],bones=p['bi'],weights=p['bw']); S.skinned(m,arm)
for (v,f,n,c,k) in pr.brush():
    M4=T.copy(); M4[:3,3]=(T@np.r_[g[0],g[1],.33+.0012,1])[:3]; S.static(S.mesh(v,f,n,c,k),M4)
# 水位
Wm=np.tile(np.eye(4),(F,1,1)); Wm[:,2,3]=st.WATER0+.04; S.anim(B.water_mesh,Wm)
# 烛光 ch0、窗光 ch1
fb=B.flame_base
L=np.zeros((F,16)); L[:,:3]=fb+[0,0,.016]; L[:,3]=.007; L[:,4:7]=np.array([1,.58,.26])*.22; L[:,8]=0; S.light(0,L)
fl=np.zeros((F,16)); fl[:,:3]=fb; fl[:,3]=.036; fl[:,4]=.0062; fl[:,5]=4.0; fl[:,8]=.8; fl[:,9]=1.0; S.flame(fl)
Lt=np.zeros((F,16)); Lt[:,:3]=B.lantern_c; Lt[:,3]=.23; Lt[:,4:7]=np.array([1,.62,.3])*.9; Lt[:,8]=2; S.light(0,Lt)
w=B.window; R=np.zeros((F,16)); R[:,:3]=w['c']+[0,-.012,0]; R[:,3:6]=w['u']; R[:,6:9]=w['v']; R[:,12]=1; R[:,13]=1; R[:,14]=.45; S.light(1,R)
for i,(pos,tgt,fo,fs) in enumerate(views):
    pos=np.array(pos,float); tgt=np.array(tgt,float); d=tgt-pos
    S.cam[i,:3]=pos; S.cam[i,3:6]=d; S.cam[i,6:9]=(0,0,1); S.cam[i,9]=fo; S.cam[i,10]=36; S.cam[i,11]=np.linalg.norm(d); S.cam[i,12]=fs; S.cam[i,13]=i
E=S.env; E[:,0]=.85; E[:,1]=7.0; E[:,2]=.5; E[:,3]=.2; E[:,4:7]=(.016,.02,.03); E[:,16:19]=(.024,.028,.036); E[:,7]=0
E[:,8:11]=(.022,.026,.033); E[:,11]=.0025; E[:,26]=40; E[:,12]=np.arange(F)*3.0; E[:,13]=1.0; E[:,14]=1.0; E[:,15]=.3; E[:,19]=float(sys.argv[2]) if len(sys.argv)>2 else 2.0
S.write(sys.argv[1]); print('written',round(time.time()-t,1), 'meshes',len(S.meshes))
