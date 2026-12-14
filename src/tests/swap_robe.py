import sys, numpy as np, pickle
sys.path.insert(0,'/home/claude/yeyu-jibei/src')
def swap(person, pkl, levels=1):
    import cloth
    from sdf import fbm
    v,T,quads,body=pickle.load(open(pkl,'rb'))
    P,T2,N=cloth.finish(v,quads,levels)
    for p in person.parts:
        if p['name']=='袍':
            rc=np.array(person.P['robe'],float); c=np.tile(rc,(len(P),1))
            c*= (1+.04*fbm(P.astype(float),.02,2,5))[:,None]
            c*= (1-.1*np.clip((.08-P[:,2])/.08,0,1))[:,None]
            bi,bw=person.w_robe(P.astype(float))
            p.update(p=P.astype('f4'),f=T2,n=N,col=c,bi=bi,bw=bw)
    return person
