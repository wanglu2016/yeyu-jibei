import sys, time, numpy as np, pickle
sys.path.insert(0,'/home/claude/yeyu-jibei/src')
import figure as fg, cloth
L=fg.landmarks(1.0)
t=time.time()
v,T,quads,body=cloth.simulate(L,{'seed':7,'bend':float(sys.argv[2]) if len(sys.argv)>2 else .8,'comp':float(sys.argv[5]) if len(sys.argv)>5 else 15,'cinch':float(sys.argv[6]) if len(sys.argv)>6 else .147},frames=int(sys.argv[3]) if len(sys.argv)>3 else 40,voxel=.01,loose=float(sys.argv[4]) if len(sys.argv)>4 else .008)
print('sim done',len(v),round(time.time()-t,1))
pickle.dump((v,T,quads,body),open(sys.argv[1],'wb'))
