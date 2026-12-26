"""E6: exact relocation policies (optimal solution of the single-epoch model) under three treatments of busy units. Parameters selected on 2022, tested on 2023.
modes: tune <city> | main <city> <json of arms> ..."""
from pol import *
import json,time
from multiprocessing import Pool
def swaps(b,k):
    b=list(b)
    for o,t,_ in json.load(open('experiments/e8.json'))['steps'][:k]: b.remove(o); b.append(t)
    return sorted(b)
def run(a):
    c=a['c']; S=dict(L(c)); f=S['scale']
    if a.get('year')==2022: S.update(S['C22'])
    rng=np.random.default_rng(1000+a['seed']); times,zones,grp=S['times'],S['zones'],S['grp']
    v=a.get('vol',1.)
    if v!=1.:
        r2=np.random.default_rng(77+a['seed']); n=len(times)
        if v<1: k=np.sort(r2.choice(n,int(n*v),replace=False)); times,zones,grp=times[k],zones[k],grp[k]
        else:
            k=r2.choice(n,int(n*(v-1)),replace=False); times=np.r_[times,times[k]+r2.uniform(-30,30,len(k)).clip(-times[k])]; zones=np.r_[zones,zones[k]]; grp=np.r_[grp,grp[k]]; o=np.argsort(times,kind='stable'); times,zones,grp=times[o],zones[o],grp[o]
    dd,sv=draw(S,rng,len(times),a.get('svc',1.)); sh=S['share']
    if a.get('conc'): r3=np.random.default_rng(99+a['seed']); s=r3.gamma(sh*a['conc']+1e-12); sh=s/s.sum()
    U=a.get('U',S['fleet']); b0=fleet(sh,U); T=S['T0']*f*a.get('cal',1.); SS=S['SS']*f*a.get('cal',1.)*a.get('rel',1.); dem=S['demand168']
    if a.get('fc'): dem=dem*np.random.default_rng(55+a['seed']).lognormal(0,a['fc'],dem.shape[1])
    out=dict(a)
    for arm,kw in a['arms'].items():
        kw=dict(kw); sw=kw.pop('sw',0); dp=kw.pop('dep',None); b=swaps(b0,sw) if sw else json.load(open(f'experiments/e6_deps_{c}.json'))[dp][0] if dp else b0; ep=kw.pop('epoch',60.); tt=kw.pop('ttl',240.); b=kw.pop('b',b)
        if not kw: pl=None
        elif 'alpha' in kw:
            from rt import RT
            pl=RT(S,T,SS,dem=dem,**kw)
        elif kw.get('mode')=='greedy': pl=make_policy(S,tau=SS,demand=dem,solver='greedy',mu=kw['mu'],rfrac=kw['rho'])
        elif kw.get('mode')=='lsgreedy': pl=make_policy(S,tau=SS,demand=dem,solver='ls',mu=kw['mu'],rfrac=kw['rho'])
        else: pl=policy(S,tau=SS,demand=dem,**kw)
        r,tr,ut,q=simulate(times,zones,dd,sv,b,T,SS.tolist(),pl,ep,tt); m=pd.Series(r).groupby(grp).agg(['mean','size']); m=m[m['size']>=30]['mean']
        out[arm]=dict(mean=float(r.mean()),p90=float(np.percentile(r,90)),le8=float((r<=8).mean()),le12=float((r<=12).mean()),reloc=tr/U/365,util=float(ut),queued=int(q),equity=float(m.max()/m.min()))
    out['arms']=a['arms']; return out
def eff(r,arm,ref='static'): return (r[ref]['mean']-r[arm]['mean'])/r[ref]['mean']*100
def job(J,name,P):
    t=time.time()
    with Pool(P) as p: R=p.map(run,J,chunksize=1)
    json.dump(R,open(f'experiments/e6_{name}.json','w')); print(name,len(J),'jobs',round(time.time()-t),'s',flush=True); return R
if __name__=='__main__':
    c=sys.argv[2]; P=int(sys.argv[3])
    if sys.argv[1]=='tune':
        G=[dict(mode=m,K=K,mu=mu,rho=rho) for m in ('full','none','soon') for K in (3,5) for mu in (1e-4,1e-3,3e-3,1e-2,3e-2) for rho in (.05,.2)]
        R=job([dict(c=c,year=2022,seed=500,arms={'static':{},'x':g}) for g in G],'tune_'+c,P); d=pd.DataFrame([dict(g,eff=eff(r,'x'),mv=r['x']['reloc']) for g,r in zip(G,R)])
        print(d.pivot_table(index=['mode','K','rho'],columns='mu',values='eff').round(2).to_string()); print(d.pivot_table(index=['mode','K','rho'],columns='mu',values='mv').round(2).to_string())
