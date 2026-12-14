import sys, time, numpy as np
sys.path.insert(0,'/home/claude/yeyu-jibei/src'); sys.path.insert(0,'/home/claude/work')
from person import Person; from rig import skin; from scenefile import SceneOut; from look import *
t=time.time()
poet=Person(dict(name='poet',age=50,skin=(196,150,120),robe=(178,166,144),collar=(150,138,118),seed=3))
print('built',round(time.time()-t,1),[ (p['name'],len(p['p'])) for p in poet.parts])
views=[((0,-2.3,.85),(0,-.05,.62)),((-1.6,-1.6,.9),(0,-.05,.62)),((-2.3,.05,.85),(0,-.05,.62)),((.9,1.1,1.0),(0,0,.62))]
S=SceneOut(len(views))
nb=len(poet.rig.names); A=np.tile(np.eye(4),(len(views),nb,1,1))
arm=S.armature(A)
for p in poet.parts:
    m=S.mesh(p['p'],p['f'],p['n'],p['col'],p['kind'],aux=p['aux'],bones=p['bi'],weights=p['bw']); S.skinned(m,arm)
studio(S,views,(0,0,.6),50,sys.argv[2],40,candle=(-.35,-.6,.75))
S.write(sys.argv[1]); print('written',round(time.time()-t,1))
