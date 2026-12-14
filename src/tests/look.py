# 通用样张：把若干网格放进一个中性摄影棚，按给定机位出图
import sys, numpy as np
sys.path.insert(0,'/home/claude/yeyu-jibei/src')
from scenefile import SceneOut
def quadgrid(S,o,u,v,nu,nv,col,kind):
    o=np.array(o,float);u=np.array(u,float);v=np.array(v,float)
    I,J=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij')
    p=(o+I[...,None]*u+J[...,None]*v).reshape(-1,3); nn=np.cross(u,v); nn/=np.linalg.norm(nn)
    a=(np.arange(nu-1)[:,None]*nv+np.arange(nv-1)[None,:]).ravel()
    F=np.concatenate([np.stack([a,a+nv,a+1],1),np.stack([a+1,a+nv,a+nv+1],1)])
    return S.mesh(p,F,np.tile(nn,(len(p),1)),col,kind)
def studio(S,views,target,focal=85,mode='sculpt',fstop=40, candle=None):
    F=len(views)
    S.static(quadgrid(S,(-3,-3,0),(6,0,0),(0,6,0),60,60,(110,92,72),'wood'))
    S.static(quadgrid(S,(-3,1.2,0),(0,0,3),(6,0,0),60,30,(150,146,140),'plaster'))
    if mode=='sculpt':
        L=np.zeros((F,16)); L[:,:3]=(-.5,-.8,.9); L[:,3]=.02; L[:,4:7]=np.array([1,.97,.92])*1.6; L[:,8]=1
        S.light(2,L)
        S.env[:,4:7]=(.12,.13,.15); S.env[:,16:19]=(.12,.13,.15); S.env[:,19]=0
    else:
        c=np.array(candle); L=np.zeros((F,16)); L[:,:3]=c; L[:,3]=.008; L[:,4:7]=np.array([1,.6,.28])*.05; L[:,8]=0
        S.light(0,L)
        fl=np.zeros((F,16)); fl[:,:3]=c-[0,0,.012]; fl[:,3]=.032; fl[:,4]=.0056; fl[:,5]=5; S.flame(fl)
        S.env[:,4:7]=(.002,.0025,.004); S.env[:,16:19]=(.002,.0025,.004); S.env[:,19]=1.3
    S.env[:,15]=.2
    for i,(pos,tgt) in enumerate(views):
        pos=np.array(pos,float); tgt=np.array(tgt if tgt is not None else target,float); d=tgt-pos
        S.cam[i,:3]=pos; S.cam[i,3:6]=d; S.cam[i,6:9]=(0,0,1); S.cam[i,9]=focal; S.cam[i,10]=36; S.cam[i,11]=np.linalg.norm(d); S.cam[i,12]=fstop; S.cam[i,13]=i
