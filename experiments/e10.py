"""E10: relocation by expected response cost. usage: e10.py <tune|abl|main|kinds|dep|fleet|lhs|epoch> <city> <procs>. All selection on 2022, everything else on 2023."""
from rt import *
from e6 import *
from e6b import table,best as best_cov
import e6b
VAR=[(None,240.),(None,120.),(240.,240.),(60.,60.)]
G=[dict(ttl=t,H=h,alpha=a,thr=th) for t,h in VAR for a in (.25,.5,1.) for th in (.02,.1)]
GR=dict(mode='greedy',mu=.037,rho=.1)
def pick(name): 
    R=json.load(open(f'experiments/e6_{name}.json')); e=[eff(r,'x') for r in R]; i=int(np.argmax(e)); return {k:v for k,v in R[i]['arms']['x'].items() if k!='b'},e[i]
def fixd(c): d=json.load(open(f'experiments/fix_opt_{c}.json')); return min((p[-1] for p in d.values()),key=lambda x:x[0])[1]
if __name__=='__main__':
    m,c,Pn=sys.argv[1],sys.argv[2],int(sys.argv[3])
    if m=='tune':
        R=job([dict(c=c,year=2022,seed=500,arms={'static':{},'x':g}) for g in G],'rt_tune_'+c,Pn)
        for g,r in sorted(zip(G,R),key=lambda z:-eff(z[1],'x')): print(round(eff(r,'x'),3),round(r['x']['reloc'],2),g)
    if m=='tunefix':
        b=fixd(c); R=job([dict(c=c,year=2022,seed=500,arms={'static':dict(b=b),'x':dict(g,b=b)}) for g in G],'rt_tunefix_'+c,Pn)
        for g,r in sorted(zip(G,R),key=lambda z:-eff(z[1],'x')): print(round(eff(r,'x'),3),round(r['x']['reloc'],2),g)
    if m=='abl22': # does the gain come from the objective, the return rule or the workloads? (2022)
        A=best_cov(c)[0]; X={'cover, return 4 h':A['aware'],'cover, no return':dict(A['aware'],ttl=None),'cover full5, no return':dict(A['full5'],ttl=None),'cover K5 mu1e-4 no return':dict(A['aware'],mu=1e-4,ttl=None),'cover K5 mu.01 no return':dict(A['aware'],mu=1e-2,ttl=None),'cover K5 mu.03 no return':dict(A['aware'],mu=3e-2,ttl=None)}
        R=job([dict(c=c,year=2022,seed=500,arms={'static':{},'x':g}) for g in X.values()],'rt_abl22_'+c,Pn); [print(k,round(eff(r,'x'),3),round(r['x']['reloc'],2)) for k,r in zip(X,R)]
    P1=lambda: pick('rt_tune_'+c)[0]
    if m=='main':
        p=P1(); A=best_cov(c)[0]; b=fixd(c); arms={'static':{},'rt':p,'rt_uniformq':dict(p,load=False),'rt_idleonly':dict(p,alpha=1.),'rt_return4h':dict(p,ttl=240.),'cover_noreturn':dict(A['aware'],ttl=None),'rt_mix25':dict(p,kind='mix0.25'),'rt_mix50':dict(p,kind='mix0.5'),'rt_le8':dict(p,kind='le8')}
        if 1: arms.update({'FIX':dict(b=b),'FIX+rt':dict(pick('rt_tunefix_'+c)[0],b=b),'FIX+rt_free':dict(p,b=b),'FIX+aware':dict(A['aware'],b=b)})
        R=job([dict(c=c,seed=s,arms={'static':{},**dict(x)}) for s in range(20) for x in (list(arms.items())[1:7],list(arms.items())[7:])],'rt_main_'+c,Pn)
        by={}
        for r in R: by.setdefault(r['seed'],{'arms':arms}).update({k:v for k,v in r.items() if k!='arms'})
        R=list(by.values()); json.dump(R,open(f'experiments/e6_rt_main_{c}.json','w')); table(R,arms); print('-- vs FIX'); 
        table(R,[a for a in arms if 'FIX' in a],{a:'FIX' for a in arms if 'FIX' in a})
    if m=='fleet':
        Us=dict(sf=(18,22,26,30,34,38,42,46),si=(14,18,22,26,30,35,40))[c]; arms={'static':{},'rt':P1()}
        R=job([dict(c=c,seed=s,U=u,arms=arms) for u in Us for s in range(5)],'rt_fleet_'+c,Pn); d=pd.DataFrame([dict(U=r['U'],eff=eff(r,'rt'),d8=(r['rt']['le8']-r['static']['le8'])*100) for r in R]); print(d.groupby('U').agg(['mean','std']).round(3).to_string())
    if m=='lhs':
        J=json.load(open(f'experiments/e6_lhs_{c}.json')); arms={'static':{},'rt':P1()}; R=job([dict({k:r[k] for k in ('c','seed','U','cal','rel','svc','vol','conc','fc')},arms=arms) for r in J],'rt_lhs_'+c,Pn)
        assert all(abs(a['static']['mean']-b['static']['mean'])<1e-9 for a,b in zip(J,R)); d=pd.read_csv(f'experiments/e6_lhs_{c}.csv'); d['rt']=[eff(r,'rt') for r in R]; d['rt_d8']=[(r['rt']['le8']-r['static']['le8'])*100 for r in R]; d.to_csv(f'experiments/e10_lhs_{c}.csv',index=False)
        for nm,q in (('all',d),('pass10',d[(d.verr.abs()<10)&(d.verr90.abs()<10)])):
            for a in ('aware','rt','rt_d8'): print(nm,len(q),a,'median',round(q[a].median(),3),'5-95',q[a].quantile([.05,.95]).round(3).tolist(),'min/max',round(q[a].min(),2),round(q[a].max(),2),'P>0',round((q[a]>0).mean(),3))
        print('rt better than aware',(d.rt>d.aware).mean()); print(d.corr('spearman')[['rt']].round(2).T.to_string())
    if m=='epoch':
        p=P1(); arms={'static':{},'ep60':p,**{f'ep{int(e)}':dict(p,epoch=e) for e in (15.,30.,120.)}}
        R=job([dict(c=c,seed=s,arms=arms) for s in range(5)],'rt_epoch_'+c,Pn); table(R,arms)
