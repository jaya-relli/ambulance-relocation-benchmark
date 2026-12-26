"""Held-out evaluation. usage: e6b.py <main|dep|fleet|lhs|epoch> <city> <procs>. Arms are selected automatically from the 2022 tuning file."""
from e6 import *
from scipy.stats import qmc
def best(c):
    R=json.load(open(f'experiments/e6_tune_{c}.json')); G=[(eff(r,'x'),{k:r['arms']['x'][k] for k in ('mode','K','mu','rho')}) for r in R]
    pick=lambda f:max((g for g in G if f(g[1])),key=lambda g:(round(g[0],6),g[1]['mu']))
    out={'full3':pick(lambda g:g['mode']=='full' and g['K']==3),'full5':pick(lambda g:g['mode']=='full' and g['K']==5),'aware':pick(lambda g:g['mode']=='none'),'oracle':pick(lambda g:g['mode']=='soon')}
    return {k:v[1] for k,v in out.items()},{k:v[0] for k,v in out.items()}
def mexclp_dep(c,b0,kmax=None,K=5):
    """fixed deployment by single-unit improvements of hour-averaged expected coverage; kmax = largest number of moved units"""
    S=L(c); z=S['demand168'].max(0)>0; d=S['demand168'].mean(0)[z]; inc=S['inc'][:,z].astype(float); q=json.load(open(f'experiments/e6_tune_{c}.json'))[0]['static']['util']; w=(1-q)*q**np.arange(K); cum=np.r_[0,np.cumsum(w)]
    a=fast_ls(np.array(b0),np.zeros((len(b0),len(inc))),inc,d,np.zeros(z.sum()),cum,K,kmax or len(b0)); n=int((a!=np.array(b0)).sum()); return sorted(int(x) for x in a),n
def table(R,arms,ref=None):
    rows=[]
    for a in arms:
        e=np.array([eff(r,a,(ref or {}).get(a,'static')) for r in R]); m={k:np.mean([r[a][k] for r in R]) for k in ('mean','p90','le8','le12','reloc','equity','queued')}
        rows.append(dict(arm=a,**m,eff=e.mean(),ci=stats.t.ppf(.975,len(e)-1)*e.std(ddof=1)/len(e)**.5 if len(e)>1 else 0,ref=(ref or {}).get(a,'static')))
    print(pd.DataFrame(rows).round(4).to_string(),flush=True)
if __name__=='__main__':
    m,c,P=sys.argv[1],sys.argv[2],int(sys.argv[3]); A,E=best(c); print('selected on 2022',c,A,{k:round(v,3) for k,v in E.items()})
    GR=dict(mode='greedy',mu=.037,rho=.1)
    if m=='main':
        arms={'static':{},'greedy':GR,**A}; R=job([dict(c=c,seed=s,arms=arms) for s in range(20)],'main_'+c,P); table(R,arms)
    if m=='dep':
        b0=fleet(L(c)['share'],L(c)['fleet']); D={'M4':mexclp_dep(c,b0,4),'Mall':mexclp_dep(c,b0)}
        print({k:(v[1],) for k,v in D.items()}); json.dump({k:v for k,v in D.items()},open(f'experiments/e6_deps_{c}.json','w'))
        arms={'static':{}, 'aware':A['aware'],'oracle':A['oracle'],'full5':A['full5']}; ref={}
        if c=='sf': 
            for k in (1,2,3,4): arms[f'S{k}']=dict(sw=k)
            for p in ('aware','oracle','full5'): arms['S4+'+p]=dict(A[p],sw=4); ref['S4+'+p]='S4'
        for k in D:
            arms[k]=dict(dep=k)
            for p in ('aware','oracle','full5'): arms[k+'+'+p]=dict(A[p],dep=k); ref[k+'+'+p]=k
        R=job([dict(c=c,seed=s,arms=arms) for s in range(5)],'dep_'+c,P); table(R,arms,ref); print('--- against assumed static'); table(R,arms)
    if m=='fleet':
        Us=dict(sf=(18,22,26,30,34,38,42,46),si=(14,18,22,26,30,35,40))[c]; arms={'static':{},'greedy':GR,**A}
        R=job([dict(c=c,seed=s,U=u,arms=arms) for u in Us for s in range(5)],'fleet_'+c,P); rl=L(c)['real']; rl=rl[(rl>0)&(rl<120)]
        d=pd.DataFrame([dict(U=r['U'],util=r['static']['util'],verr=(r['static']['mean']/rl.mean()-1)*100,verr90=(r['static']['p90']/np.percentile(rl,90)-1)*100,**{a:eff(r,a) for a in arms if a!='static'}) for r in R]); print(d.groupby('U').mean().round(3).to_string()); print(d.groupby('U').std().round(3).to_string())
    if m=='lhs':
        N=120; X=qmc.LatinHypercube(d=7,seed=dict(sf=1,si=2)[c]).random(N); lo,hi=dict(sf=(22,44),si=(18,44))[c]; arms={'static':{},'greedy':GR,**{k:A[k] for k in ('full3','aware','oracle')}}
        J=[dict(c=c,seed=i,U=int(round(lo+x[0]*(hi-lo))),cal=.85+.3*x[1],rel=.5+.75*x[2],svc=.85+.3*x[3],vol=.85+.3*x[4],conc=float(np.exp(np.log(30)+x[5]*np.log(1000/30))),fc=.4*x[6],arms=arms) for i,x in enumerate(X)]
        R=job(J,'lhs_'+c,P); rl=L(c)['real']; rl=rl[(rl>0)&(rl<120)]; aa=[a for a in arms if a!='static']
        d=pd.DataFrame([{**{k:r[k] for k in ('U','cal','rel','svc','vol','conc','fc')},'util':r['static']['util'],'verr':(r['static']['mean']/rl.mean()-1)*100,'verr90':(r['static']['p90']/np.percentile(rl,90)-1)*100,**{a:eff(r,a) for a in aa}} for r in R]); d.to_csv(f'experiments/e6_lhs_{c}.csv',index=False)
        for nm,q in (('all',d),('pass10',d[(d.verr.abs()<10)&(d.verr90.abs()<10)])):
            for a in aa: print(c,nm,len(q),a,'median',q[a].median().round(3),'5-95',q[a].quantile([.05,.95]).round(3).tolist(),'range',q[a].min().round(2),q[a].max().round(2),'P(>0)',(q[a]>1e-9).mean().round(3),'P(<0)',(q[a]<-1e-9).mean().round(3))
        print(d.corr('spearman')[aa].round(2).to_string())
    if m=='epoch':
        o=A['aware']; arms={'static':{},'ep60':o}
        for ep in (15.,30.,120.): arms[f'ep{int(ep)}']=dict(o,epoch=ep)
        for tt in (120.,480.): arms[f'ttl{int(tt)}']=dict(o,ttl=tt)
        R=job([dict(c=c,seed=s,arms=arms) for s in range(5)],'epoch_'+c,P); table(R,arms)
