"""Test on 2023 of everything selected on 2022, and robustness of the comparison to how the system was measured. usage: pol2_test.py main|rob PROCS"""
import sys,json,os,numpy as np
import pol2 as Q
from pol2 import *
def load_sel():
    L=json.load(open('experiments/pol2_list.json'))['L']; T=json.load(open('experiments/pol2_tune.json')); b=lambda c,md:min((t for t in T if t['cov']==c and t['g']['mode']==md),key=lambda t:t['v'])['g']
    d=Q.demlist(); near=D[:B,K0:].argmin(0)
    return {'as run (places and choice from logs)':dict(places='bau',kappa=kap),'places from logs, closest unit':dict(places='bau'),
     'posts by demand':dict(post=d),'optimized posts':dict(post=L),
     'freed units, response-time':dict(post=L,**b(False,1)),'freed units, coverage':dict(post=L,cov=True,**b(True,1)),
     'hourly moves, response-time':dict(post=L,**b(False,2)),'hourly moves, coverage':dict(post=L,cov=True,**b(True,2)),
     'hourly moves from demand posts':dict(post=d,**b(False,2))}
VAR={'base':{},'pad0':dict(pad=0.),'pad60':dict(pad=60.),'gap3':dict(gap=3.),'gap7':dict(gap=7.),'hosp near':dict(hosp='near'),'hosp zsfg':dict(hosp='zsfg')}
def one(a):
    v,nm,seed=a; k=dict(SEL[nm]); y=2023
    if v in VAR and v!='base': Q._c[y]=Q._c.get((y,v)) or Sim(get(y,**VAR[v]),TR); Q._c[(y,v)]=Q._c[y]
    elif v=='base': Q._c[y]=Q._c.get((y,v)) or Sim(get(y),TR); Q._c[(y,v)]=Q._c[y]
    return v,nm,seed,Q.score(y,(seed,),**k)[0]
SEL=load_sel() if os.path.exists('experiments/pol2_tune.json') else {}
if __name__=='__main__':
    m,P=sys.argv[1],int(sys.argv[2]); J=[(v,n,s) for v in (['base'] if m=='main' else [x for x in VAR if x!='base']) for n in SEL for s in (range(1000,1010) if m=='main' else (1000,1001))]
    for v in {j[0] for j in J}: get(2023,**VAR[v])
    J.sort(key=lambda j:j[0])
    with Pool(P) as pool: R=pool.map(one,J,chunksize=1)
    json.dump(R,open(f'experiments/pol2_test_{m}.json','w')); O=summ(get(2023)['obs'][get(2023)['meas']],get(2023)['urg'][get(2023)['meas']]); print('observed',{k:round(float(x),2) for k,x in O.items()})
    for v in dict.fromkeys(j[0] for j in J):
        ref=np.array([r[3]['mean'] for r in R if r[0]==v and r[1]=='optimized posts']); print('==',v)
        for n in SEL:
            q=[r[3] for r in R if r[0]==v and r[1]==n]; x=np.array([a['mean'] for a in q]); g=(1-x/ref)*100; print(f"  {n:38s} mean {x.mean():6.2f} vs optimized {g.mean():+6.2f}% (sd {g.std(ddof=1):.2f})",{k:round(float(np.mean([a[k] for a in q])),2) for k in ('p90','urg','nor','urg90','le8u','moves','drive')})
