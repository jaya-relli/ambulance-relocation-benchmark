"""Strong fixed-deployment control: best-improvement search over single-unit changes of the home stations by simulated 2022 mean response time.
Starts: assumed basing, and the optimum of the hour-averaged expected response cost. Candidates screened by the cost model (top 160), final step checked on ALL changes."""
from rt import *
import json,time
from multiprocessing import Pool
c=sys.argv[1]; Pn=int(sys.argv[2]); S=dict(L(c)); S.update(S['C22']); f=S['scale']; T=S['T0']*f; N=len(S['times']); dd,sv=draw(S,np.random.default_rng(1500),N); B=len(T)
def sim(b): return float(simulate(S['times'],S['zones'],dd,sv,b,T,None,None)[0].mean())
r=RT(S,T,S['SS']*0.,H=1.); wm=np.ascontiguousarray(S['demand168'][:,S['demand168'].max(0)>0].mean(0)); wm=wm/wm.sum(); r.w=np.tile(wm,(168,1))
def model(b,q): cn=np.bincount(b,minlength=B).astype(np.int32); v=np.zeros((B,B)); lib_.singles(*r.head(cn,0,np.full(B,float(q))),cn.ctypes.data,r.SS.ctypes.data,1.,1.,v.ctypes.data); v[cn==0]=-1e18; np.fill_diagonal(v,-1e18); return v
def chg(b,o,d): b=list(b); b.remove(o); b.append(d); return sorted(b)
if __name__=='__main__':
    q=json.load(open(f'experiments/e6_tune_{c}.json'))[0]['static']['util']; b0=list(S['bases']); b1=b0
    while True:
        v=model(b1,q); i=int(v.argmax())
        if v.flat[i]<1e-9: break
        b1=chg(b1,*divmod(i,B))
    out={}
    with Pool(Pn) as p:
        for nm,b in (('assumed',b0),('model',b1)):
            cur=sim(b); path=[(cur,b)]; t=time.time(); print(nm,'start',round(cur,4),flush=True)
            while True:
                v=model(b,q); o=np.argsort(-v,axis=None); o=[divmod(int(i),B) for i in o if v.flat[i]>-1e17]; best=None
                for part in (o[:160],o[160:]):
                    R=p.map(sim,[chg(b,*m) for m in part],chunksize=4); k=int(np.argmin(R))
                    if R[k]<cur-1e-3: best=(R[k],part[k]); break
                if best is None: break
                cur=best[0]; b=chg(b,*best[1]); path.append((cur,b)); print(nm,len(path)-1,best[1],round(cur,4),round(time.time()-t),'s',flush=True)
                json.dump(dict(out,**{nm:path}),open(f'experiments/fix_opt_{c}.json','w'))
            out[nm]=path; json.dump(out,open(f'experiments/fix_opt_{c}.json','w'))
    print('moved from assumed',{k:sum((np.bincount(v[-1][1],minlength=B)-np.bincount(b0,minlength=B)).clip(0)) for k,v in out.items()})
