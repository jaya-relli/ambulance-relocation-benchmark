"""E12 (San Francisco): how much of the gain is placement and how much is reacting? Fixed deployments: assumed, coverage model, response-cost model (no simulation),
time-averaged deployment of the response-time policy on 2022 (frozen), best found by simulation on 2022. On each: the response-time policy as selected and retuned on 2022. Test 2023."""
from e10 import *
def model_dep(c):
    S=L(c); f=S['scale']; T=S['T0']*f; r=RT(S,T,S['SS']*0.,H=1.); B=r.B; wm=S['demand168'][:,S['demand168'].max(0)>0].mean(0); r.w=np.tile(wm/wm.sum(),(168,1)); r.at=np.full(168,r.at.mean()); k=np.bincount(S['bases'],minlength=B).astype(np.int32); best=(1e9,None); U=int(k.sum())
    def E(k): q=r.qvec(k,0,.33,200); return lib_.ecost(*r.head(k,0,q))
    cur=E(k)
    while True:   # best improvement; the ten best changes under fixed loads are re-evaluated with updated loads
        q=r.qvec(k,0,.33,200); v=np.zeros((B,B)); lib_.singles(*r.head(k,0,q),k.ctypes.data,r.SS.ctypes.data,1.,1.,v.ctypes.data); v[k==0]=-1e18; np.fill_diagonal(v,-1e18); b=None
        for i in np.argsort(-v,axis=None)[:60]:
            o,d=divmod(int(i),B); k2=k.copy(); k2[o]-=1; k2[d]+=1; e=E(k2)
            if e<cur-1e-6 and (b is None or e<b[0]): b=(e,k2)
        if b is None: return [x for x in range(B) for _ in range(k[x])]
        cur,k=b
def frozen(c,p):
    S=dict(L(c)); S.update(S['C22']); f=S['scale']; kw=dict(p); ttl=kw.pop('ttl'); r=RT(S,S['T0']*f,S['SS']*f,**kw); acc=np.zeros(r.B); n=[0]
    def rec(idle,t,asg): acc[:]+=np.bincount(asg,minlength=r.B); n[0]+=1; return r(idle,t,asg)
    dd,sv=draw(S,np.random.default_rng(1500),len(S['times'])); simulate(S['times'],S['zones'],dd,sv,S['bases'],S['T0']*f,(S['SS']*f).tolist(),rec,60.,ttl); return fleet(acc/acc.sum(),len(S['bases']))
if __name__=='__main__':
    c='sf'; Pn=int(sys.argv[1]); p=pick('rt_tune_'+c)[0]; b0=np.bincount(L(c)['bases'],minlength=45); dp=json.load(open('experiments/e6_deps_sf.json'))
    D={'assumed':list(L(c)['bases']),'cov4':dp['M4'][0],'cov6':dp['Mall'][0],'sim4':swaps(L(c)['bases'],4),'model':model_dep(c),'frozen':frozen(c,p),'best':fixd(c)}; D={k:[int(x) for x in v] for k,v in D.items()}
    mv={k:int((np.bincount(v,minlength=45)-b0).clip(0).sum()) for k,v in D.items()}; print('units moved',mv,flush=True); json.dump(dict(D=D,moved=mv),open('experiments/e12_deps.json','w'))
    J=[(k,g) for k in D if k not in('assumed','best') for g in G]; R=json.load(open('experiments/e6_rt_retune_dep.json')) if 'reuse' in sys.argv else job([dict(c=c,year=2022,seed=500,arms={'static':dict(b=D[k]),'x':dict(g,b=D[k])}) for k,g in J],'rt_retune_dep',Pn); assert len(R)==len(J) and all(r['arms']['static']['b']==D[k] and all(r['arms']['x'][q]==v for q,v in g.items()) for (k,g),r in zip(J,R)); T={'assumed':(p,None),'best':pick('rt_tunefix_sf')}
    for k in D:
        if k not in T: q=[(eff(r,'x'),g) for (kk,g),r in zip(J,R) if kk==k]; e,g=max(q,key=lambda z:z[0]); T[k]=(g,e)
    [print(k,'retuned on 2022',v) for k,v in T.items()]
    arms={'static':{}}
    for k,b in D.items(): arms[k]=dict(b=b); arms[k+'+sel']=dict(p,b=b); arms[k+'+ret']=dict(T[k][0],b=b)
    ks=list(arms)[1:]; R=job([dict(c=c,seed=s,arms={'static':{},**{a:arms[a] for a in part}}) for s in range(5) for part in (ks[:7],ks[7:14],ks[14:])],'rt_dep_sf',Pn); by={}
    for r in R: by.setdefault(r['seed'],{}).update({k:v for k,v in r.items()})
    R=list(by.values()); json.dump(R,open('experiments/e6_rt_dep_sf.json','w')); table(R,arms); table(R,ks,{a:a.split('+')[0] for a in ks})
