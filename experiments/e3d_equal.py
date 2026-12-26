"""E3d: random bits + repair with the SAME NUMBER of decoded samples as each QUBO solver had in 2 s (E3 equalises time instead)."""
from e3_solvers import *
import pandas as pd
R=[r for r in json.load(open('experiments/e3_main.json')) if r['arm']=='repair_stay']; I={}; out=[]
for r in R:
    n,s=r['n'],r['s']
    if (n,s) not in I: I[n,s]=setup(n,s)
    inst,p,B,cm,ex,_=I[n,s]; k=r['runs']; rng=np.random.default_rng([7,n,s,k]); g=[]
    for rep in range(30):
        b=-np.inf
        for _ in range(k): b=max(b,p.f(p.repair((rng.random((p.A,p.B))<1/p.B).astype(int))))
        g.append((ex-b)/cm*100)
    out.append(dict(n=n,s=s,solver=r['solver'],runs=k,qubo=r['gap'],rand=float(np.median(g)),qhit=abs(r['gap'])<1e-4,rhit=float(np.mean(np.abs(g)<1e-4))))
json.dump([{k:(bool(v) if isinstance(v,(bool,np.bool_)) else v) for k,v in o.items()} for o in out],open('experiments/e3d_equal.json','w')); d=pd.DataFrame(out)
print(d.groupby(['solver','n']).agg(runs=('runs','median'),qubo=('qubo','median'),rand=('rand','median'),qhit=('qhit','mean'),rhit=('rhit','mean'),qubo_better=('qubo',lambda x:(x<d.loc[x.index,'rand']-1e-6).sum()),rand_better=('qubo',lambda x:(x>d.loc[x.index,'rand']+1e-6).sum())).round(2).to_string())
