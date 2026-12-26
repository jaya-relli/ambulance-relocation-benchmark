"""E2c: success probability per read of simulated annealing on the logical QUBO (no noise, no embedding) for each guaranteed penalty; 20 instances per size where moving helps."""
from e3_solvers import *
PENS=('R','C','P0+0.001m','P0+0.1m','P0+1m')
def one(a):
    n,s=a; k=0
    while True:
        rng=np.random.default_rng([91,n,s,k]); inst=random_instance(rng,n,n,2*n,2,rmin=1); p=Prob(inst); ex=solve_milp(p)[0]; k+=1
        if ex-p.f(p.cur)>1e-6: break
    B=bounds(inst); P0=B['stay']-1e-3; m=B['m']; out=[]; sa=SimulatedAnnealingSampler()
    for nm,P in zip(PENS,(B['R'],B['C'],P0+.001*m,P0+.1*m,P0+m)):
        bqm=to_bqm(build(inst,P)); N=len(bqm.variables)
        for sw in (1000,10000):
            ss=sa.sample(bqm,num_reads=200,num_sweeps=sw,seed=s); Z=ss.record.sample[:,np.argsort(np.array(list(ss.variables)))]; f=o=0
            for z in Z:
                x,y=decode(z[:inst.n_core_vars].astype(int),inst)
                if is_feasible(x,y,inst): f+=1; o+=abs(objective(x,y,inst)-ex)<1e-6
            out.append(dict(n=n,s=s,pen=nm,sweeps=sw,feas=f/200,opt=o/200))
    return out
if __name__=='__main__':
    with Pool(2) as pool: R=[r for x in pool.imap_unordered(one,[(n,s) for n in (2,3,4,6) for s in range(20)]) for r in x]
    json.dump(R,open('experiments/e2c_success.json','w')); import pandas as pd; d=pd.DataFrame(R)
    print(d.groupby(['sweeps','n','pen'])[['feas','opt']].mean().unstack('pen').round(3).to_string())
