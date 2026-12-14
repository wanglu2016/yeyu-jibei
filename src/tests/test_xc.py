import sys, time, numpy as np
sys.path.insert(0,'/home/claude/yeyu-jibei/src')
from scenefile import SceneOut; from person import Person, cached; import pose as po, props as pr, stage_xichuang as xc
from sdf import mesh
t=time.time()
F=4; S=SceneOut(F); X=xc.Xichuang(S); O=xc.ORIGIN
poet=Person(dict(name='poet',age=50,skin=(194,148,118),robe=(150,168,182),collar=(120,138,150),belt=(46,34,28),seed=3))
jun=Person(dict(name='jun',age=42,sex='neutral',slim=.7,skin=(200,156,128),robe=(112,52,44),collar=(90,40,34),belt=(40,30,26),seed=9,beard=False))
print('people',round(time.time()-t,1))
locP,MP=po.pose_seated(poet,head=(-.05,.0,.05))
# 烛芯在君的局部坐标
Tj=X.place_jun; inv=np.linalg.inv(Tj); wick_l=(inv@np.r_[X.flame_base,1])[:3]
locJ,MJ,g=po.pose_trim(jun,wick_l+[0,0,-.005])
for P_,M_,T_ in ((poet,MP,X.place_poet),(jun,MJ,Tj)):
    arm=S.armature(np.tile((T_@M_)[None],(F,1,1,1)))
    for p in P_.parts:
        m=S.mesh(p['p'],p['f'],p['n'],p['col'],p['kind'],aux=p['aux'],bones=p['bi'],weights=p['bw']); S.skinned(m,arm)
# 交股剪：握在右手里，刃尖朝烛芯
sv,sf,sn=cached(('scissors',2),lambda: mesh(pr.scissors_tang(.25),(-.08,-.04,-.01),(.1,.04,.01),.0004))
gw=(Tj@np.r_[g,1])[:3]; d=X.flame_base-gw; d/=np.linalg.norm(d); side=np.cross(d,[0,0,1]); side/=np.linalg.norm(side); up=np.cross(side,d)
M4=np.eye(4); M4[:3,0]=d; M4[:3,1]=side; M4[:3,2]=up; M4[:3,3]=gw-d*.015
S.static(S.mesh(sv,sf,sn,(70,66,62),'iron'),M4)
fb=X.flame_base
L=np.zeros((F,16)); L[:,:3]=fb+[0,0,.014]; L[:,3]=.006; L[:,4:7]=np.array([1,.62,.3])*.3; L[:,8]=0; S.light(0,L)
fl=np.zeros((F,16)); fl[:,:3]=fb; fl[:,3]=.03; fl[:,4]=.0058; fl[:,5]=5.0; fl[:,8]=.0; fl[:,9]=0; S.flame(fl)
md=X.moon_dir; Lm=np.zeros((F,16)); Lm[:,:3]=md; Lm[:,3]=.01; Lm[:,4:7]=np.array([.55,.66,.95])*.32; Lm[:,8]=1; S.light(2,Lm)
tc=X.table_c
views=[(tc+[.9,-1.6,.75],tc+[0,.55,.45],40,4),(tc+[1.6,.2,1.1],tc+[-.6,0,.2],28,8),(tc+[.42,-.05,.62],fb+[-.04,-.05,-.02],60,2.8),(O+[-6.5,1.5,1.4],tc+[0,0,.45],35,8)]
for i,(pos,tgt,fo,fs) in enumerate(views):
    pos=np.array(pos,float); tgt=np.array(tgt,float); d=tgt-pos
    S.cam[i,:3]=pos; S.cam[i,3:6]=d; S.cam[i,6:9]=(0,0,1); S.cam[i,9]=fo; S.cam[i,10]=36; S.cam[i,11]=np.linalg.norm(d); S.cam[i,12]=fs; S.cam[i,13]=i
E=S.env; E[:,4:7]=(.0025,.0035,.0075); E[:,16:19]=(.005,.0065,.011); E[:,7]=1; E[:,20:23]=md; E[:,23]=1.0; E[:,25]=.6; E[:,12]=10; E[:,15]=.3; E[:,19]=float(sys.argv[2]) if len(sys.argv)>2 else 1.4
S.write(sys.argv[1]); print('written',round(time.time()-t,1))
