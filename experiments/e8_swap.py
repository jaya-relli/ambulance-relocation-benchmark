import sys,json; sys.path[:0]=['experiments','src']
from e4 import *
from multiprocessing import Pool
S=dict(L('sf')); f=S['scale']; S22=dict(S,**S['C22']); T=S['T0']*f; SS=S['SS']*f; B=len(SS)
def m22(bs):
    rng=np.random.default_rng(1500); dd,sv=draw(S22,rng,len(S22['times'])); return simulate(S22['times'],S22['zones'],dd,sv,bs,T,None)[0].mean()
def ev(a):
    s,sets=a; rng=np.random.default_rng(1000+s); dd,sv=draw(S,rng,len(S['times'])); r={}
    for nm,(bs,o) in sets.items():
        x,tr,_,q=simulate(S['times'],S['zones'],dd,sv,bs,T,SS.tolist(),make_policy(S,solver='ls',mu=1e-4,rfrac=.05,tau=SS) if o else None); r[nm]=[float(x.mean()),float(np.percentile(x,90)),float((x<=8).mean()),float((x<=12).mean()),tr/38/365]
    return r
if __name__=='__main__':
    cur=list(S['bases']); m0=m22(cur); print('2022 base',m0); hist={'static':(list(cur),0),'opt':(list(cur),1)}; steps=[]
    with Pool(2) as p:
        for k in range(4):
            c=[(o,d) for o in sorted(set(cur)) for d in range(B) if d!=o and (d in (29,30,12,3,9) or cur.count(d)==0)]
            def mk(o,d): b=list(cur); b.remove(o); b.append(d); return sorted(b)
            r=p.map(m22,[mk(*x) for x in c],chunksize=8); i=int(np.argmin(r))
            if r[i]>=m0: break
            print(k+1,'move',c[i],'2022 eff%',(steps[0][2] if 0 else (m22(S['bases'])-r[i])/m22(S['bases'])*100)); steps.append((int(c[i][0]),int(c[i][1]),float(r[i]))); cur=mk(*c[i]); m0=r[i]; hist[f'swap{k+1}']=(list(cur),0); sys.stdout.flush()
        hist['swapL_opt']=(list(cur),1); R=p.map(ev,[(s,hist) for s in range(5)],chunksize=1)
    for nm in hist: print(nm,np.mean([r[nm] for r in R],0).round(4),'eff%',np.mean([(r['static'][0]-r[nm][0])/r['static'][0]*100 for r in R]).round(3))
    json.dump(dict(steps=steps,runs=R),open('experiments/e8.json','w'))
