"""E4: DES experiments with training-year calibration and calibrated relocation trips. modes: tune main fleet lhs"""
import sys,pickle,time,json; sys.path[:0]=['experiments','src']
from des import *
_c={}
def L(c):
    if c not in _c: _c[c]=pickle.load(open(f'experiments/{c}.pkl','rb'))
    return _c[c]
def run(a):
    c=a['c']; S=dict(L(c)); f=S['scale']
    if a.get('year')==2022: S.update(S['C22'])
    rng=np.random.default_rng(1000+a['seed']); times,zones,grp,real=S['times'],S['zones'],S['grp'],S['real']
    v=a.get('vol',1.)
    if v!=1.:
        r2=np.random.default_rng(77+a['seed']); n=len(times)
        if v<1: k=np.sort(r2.choice(n,int(n*v),replace=False)); times,zones,grp=times[k],zones[k],grp[k]
        else:
            k=r2.choice(n,int(n*(v-1)),replace=False); times=np.r_[times,times[k]+r2.uniform(-30,30,len(k)).clip(-times[k])]; zones=np.r_[zones,zones[k]]; grp=np.r_[grp,grp[k]]; o=np.argsort(times,kind='stable'); times,zones,grp=times[o],zones[o],grp[o]
    dd,sv=draw(S,rng,len(times),a.get('svc',1.)); sh=S['share']
    if a.get('conc'): r3=np.random.default_rng(99+a['seed']); s=r3.gamma(sh*a['conc']+1e-12); sh=s/s.sum()
    U=a.get('U',S['fleet']); b=fleet(sh,U); T=S['T0']*f*a.get('cal',1.); SS=S['SS']*f*a.get('cal',1.)*a.get('rel',1.)
    dem=S['demand168']
    if a.get('fc'): dem=dem*np.random.default_rng(55+a['seed']).lognormal(0,a['fc'],dem.shape[1])
    out=dict(a)
    for arm,kw in a['arms'].items():
        pol=None if kw is None else make_policy(S,tau=SS,demand=dem,**{k:x for k,x in kw.items() if k not in('epoch','ttl')})
        kw=kw or {}
        r,tr,ut,q=simulate(times,zones,dd,sv,b,T,SS.tolist(),pol,kw.get('epoch',60.),kw.get('ttl',240.))
        m=pd.Series(r).groupby(grp).agg(['mean','size']); m=m[m['size']>=30]['mean']
        out[arm]=dict(mean=float(r.mean()),p90=float(np.percentile(r,90)),le8=float((r<=8).mean()),le12=float((r<=12).mean()),reloc=tr/U/365,util=float(ut),queued=int(q),equity=float(m.max()/m.min()))
    out['arms']=list(a['arms']); return out
def job(js,name,P=4):
    from multiprocessing import Pool
    t=time.time()
    with Pool(P) as p: R=p.map(run,js,chunksize=1)
    json.dump(R,open(f'experiments/e4_{name}.json','w')); print(name,len(js),'jobs',round(time.time()-t),'s'); return R
def eff(r,arm): return (r['static']['mean']-r[arm]['mean'])/r['static']['mean']*100
if __name__=='__main__':
    m=sys.argv[1]
    if m=='tune':
        c=sys.argv[2]; J=[dict(c=c,year=2022,seed=500,arms={'static':None,'x':dict(solver=s,mu=mu,rfrac=rf)}) for s in ('greedy','ls') for mu in (0,.0003,.001,.003,.01,.037) for rf in (.1,.2,.4)]
        R=job(J,'tune_'+c,3); d=pd.DataFrame([dict(s=j['arms']['x']['solver'],mu=j['arms']['x']['mu'],rf=j['arms']['x']['rfrac'],eff=eff(r,'x'),rel=r['x']['reloc']) for j,r in zip(J,R)]); print(d.pivot_table(index=['s','mu'],columns='rf',values=['eff','rel']).round(3).to_string())
    if m=='tune2':
        A=[dict(solver='greedy',mu=mu,rfrac=rf) for mu in (.02,.06,.1) for rf in (.05,.1)]+[dict(solver='ls',mu=mu,rfrac=rf) for mu in (.00003,.0001,.0003,.0006) for rf in (.05,.1)]
        R=job([dict(c='sf',year=2022,seed=500,arms={'static':None,'x':a}) for a in A],'tune2_sf',6)
        for a,r in zip(A,R): print(a,round(eff(r,'x'),3),round(r['x']['reloc'],3))
    ARMS={'static':None,'greedy':dict(solver='greedy',mu=.037,rfrac=.1),'opt':dict(solver='ls',mu=float(sys.argv[3]) if len(sys.argv)>3 else .0003,rfrac=float(sys.argv[4]) if len(sys.argv)>4 else .1)}
    if m=='main':
        c=sys.argv[2]; R=job([dict(c=c,seed=s,arms=ARMS) for s in range(20)],'main_'+c,int(sys.argv[5]))
        d=pd.DataFrame([dict(arm=a,seed=r['seed'],**r[a]) for r in R for a in ARMS]); print(d.groupby('arm').mean().round(4).drop(columns='seed').to_string()); rl=L(c)['real']; rl=rl[(rl>0)&(rl<120)]; s=d[d.arm=='static']; print('valid err mean,p90',s['mean'].mean()/rl.mean()-1,s.p90.mean()/np.percentile(rl,90)-1)
        for a in ('greedy','opt'):
            x=np.array([r['static']['mean']-r[a]['mean'] for r in R]); print(a,'diff',x.mean().round(4),'+-',(stats.t.ppf(.975,19)*x.std(ddof=1)/20**.5).round(4),'pct',np.mean([eff(r,a) for r in R]).round(3))
    if m=='fleet':
        c=sys.argv[2]; Us=dict(sf=(18,22,26,30,34,38,42,46),si=(14,18,22,26,30,35,40))[c]
        R=job([dict(c=c,seed=s,U=u,arms=ARMS) for u in Us for s in range(5)],'fleet_'+c,int(sys.argv[5])); rl=L(c)['real']; rl=rl[(rl>0)&(rl<120)]
        d=pd.DataFrame([dict(U=r['U'],util=r['static']['util'],queued=r['static']['queued'],verr=(r['static']['mean']/rl.mean()-1)*100,verr90=(r['static']['p90']/np.percentile(rl,90)-1)*100,greedy=eff(r,'greedy'),opt=eff(r,'opt'),rel_g=r['greedy']['reloc'],rel_o=r['opt']['reloc']) for r in R]); print(d.groupby('U').agg(['mean']).round(3).to_string()); print(d.groupby('U')[['greedy','opt']].std().round(3).to_string())
    if m=='lhs':
        from scipy.stats import qmc
        c=sys.argv[2]; N=120; X=qmc.LatinHypercube(d=7,seed=dict(sf=1,si=2)[c]).random(N); lo,hi=dict(sf=(22,44),si=(18,44))[c]
        J=[dict(c=c,seed=i,U=int(round(lo+x[0]*(hi-lo))),cal=.85+.3*x[1],rel=.5+.75*x[2],svc=.85+.3*x[3],vol=.85+.3*x[4],conc=float(np.exp(np.log(30)+x[5]*np.log(1000/30))),fc=.4*x[6],arms=ARMS) for i,x in enumerate(X)]
        R=job(J,'lhs_'+c,int(sys.argv[5])); rl=L(c)['real']; rl=rl[(rl>0)&(rl<120)]
        d=pd.DataFrame([{**{k:r[k] for k in ('U','cal','rel','svc','vol','conc','fc')},'util':r['static']['util'],'verr':(r['static']['mean']/rl.mean()-1)*100,'verr90':(r['static']['p90']/np.percentile(rl,90)-1)*100,'greedy':eff(r,'greedy'),'opt':eff(r,'opt')} for r in R]); d.to_csv(f'experiments/lhs_{c}.csv',index=False)
        for nm,q in (('all',d),('pass10',d[(d.verr.abs()<10)&(d.verr90.abs()<10)])):
            for a in ('greedy','opt'): print(c,nm,len(q),a,'median',q[a].median().round(3),'5-95',q[a].quantile([.05,.95]).round(3).tolist(),'P(>0)',(q[a]>0).mean().round(3),'P(>=0)',(q[a]>-1e-9).mean().round(3))
        print(d.corr('spearman')[['greedy','opt']].round(2).to_string())
    if m=='epoch':
        o=ARMS['opt']; A={'static':None}
        for ep in (30.,60.,120.): A[f'ep{int(ep)}']=dict(o,epoch=ep)
        for tt in (120.,480.): A[f'ttl{int(tt)}']=dict(o,ttl=tt)
        R=job([dict(c='sf',seed=s,arms=A) for s in range(5)],'epoch_sf',5)
        for a in A:
            if a!='static': x=[eff(r,a) for r in R]; print(a,np.mean(x).round(3),np.std(x,ddof=1).round(3),np.mean([r[a]['reloc'] for r in R]).round(3))
