"""E3 (corrected instances): one 'arm' per run. raw = penalized samples as returned; repair = same samples decoded; native = search on assignments.
Penalties: R (global), C (C_max+eps), stay (P0+0.1m), staym (P0+m), adaptive. warm = QUBO solver started from the encoded stay-put state. random = random bits + repair."""
import sys,json,time,numpy as np
sys.path[:0]=['experiments','src']
from multiprocessing import Pool
import itertools,dimod
from lib import *
from inst import random_instance
from e1_bound import bounds,build
from dmexclp_reference import decode,objective,is_feasible
from dmexclp_ga_aco_pso import ga_solve,aco_solve,pso_solve
from dwave.samplers import SimulatedAnnealingSampler,TabuSampler
T=float(sys.argv[1]) if len(sys.argv)>1 else 2.; NI=int(sys.argv[2]) if len(sys.argv)>2 else 10
def to_bqm(Q):
    U=np.triu(Q,1); i,j=np.nonzero(U); return dimod.BQM.from_numpy_vectors(np.diag(Q).copy(),(i,j,U[i,j]),0.0,'BINARY')
def encode(p,a,Q,nc):
    """full bit string (x,y,slack) of assignment a: slack groups are independent given (x,y), so enumerate each."""
    N=len(Q); z=np.zeros(N); z[np.arange(p.A)*p.B+a]=1; c=np.minimum(p.c0+p.inc[a].sum(0),p.K).astype(int)
    for j in range(p.J): z[p.A*p.B+j*p.K:p.A*p.B+j*p.K+c[j]]=1
    S=np.triu(Q,1); S=S+S.T; left=set(range(nc,N))
    while left:
        g=[left.pop()]; 
        for u in g:
            for v in list(left):
                if S[u,v]!=0: g.append(v); left.discard(v)
        b=None
        for bits in itertools.product((0,1),repeat=len(g)):
            z[g]=bits; e=sum(z[u]*(Q[u,u]+S[u]@z) for u in g)-.5*sum(S[u,v]*z[u]*z[v] for u in g for v in g)
            if b is None or e<b[0]-1e-12: b=(e,bits)
        z[g]=b[1]
    return z
def pt(Q,rng,R=6,sw=50):
    S=np.triu(Q,1); S=S+S.T; d=np.diag(Q); n=len(d); lo=np.median(np.abs(d))*.02+1e-6; Ts=np.geomspace(lo,np.abs(Q).max(),R)
    Z=rng.integers(0,2,(R,n)).astype(float); F=Z@S+d; E=np.einsum('ij,ij->i',Z@np.triu(Q),Z); be,bz=E.min(),Z[E.argmin()].copy()
    for s in range(sw):
        for i in rng.permutation(n):
            de=(1-2*Z[:,i])*F[:,i]; ac=rng.random(R)<np.exp(-np.clip(de/Ts,0,700))
            if ac.any():
                dz=np.where(ac,1-2*Z[:,i],0.); Z[:,i]+=dz; F+=dz[:,None]*S[i]; E+=np.where(ac,de,0)
        m=E.argmin()
        if E[m]<be: be,bz=E[m],Z[m].copy()
        for r in range(R-1):
            if rng.random()<np.exp(min(0,(1/Ts[r]-1/Ts[r+1])*(E[r]-E[r+1]))): Z[[r,r+1]]=Z[[r+1,r]];F[[r,r+1]]=F[[r+1,r]];E[[r,r+1]]=E[[r+1,r]]
    return bz.astype(int),be
def setup(n,s):
    rng=np.random.default_rng([556,n,s]); inst=random_instance(rng,n,n,2*n,2,rmin=1); p=Prob(inst); B=bounds(inst); cm=float(inst.demand.sum()*inst.weights.sum()); ex,_,st,mt=solve_milp(p,120); return inst,p,B,cm,ex,mt
def cell(a):
    n,s,T,which=a; inst,p,B,cm,ex,mt=setup(n,s); g=greedy(p); gap=lambda v:None if v is None or v==-np.inf else float((ex-v)/cm*100); out=[]
    PEN=dict(R=B['R'],stay=B['stay']+.1*B['m'],staym=B['staym'])
    def loop(arm,nm,fn,P=None):
        t0=time.perf_counter(); k=f=0; raw=rep=-np.inf
        while time.perf_counter()-t0<T:
            z=np.asarray(fn(k)).astype(int); k+=1; x,y=decode(z[:inst.n_core_vars],inst); rep=max(rep,p.f(p.repair(x))); ok=is_feasible(x,y,inst)
            if ok: f+=1; raw=max(raw,objective(x,y,inst))
            if P is not None: P[0]=min(max(P[0]*(.7 if ok else 1.5),B['staym']*1e-3),B['R']*10)
        out.append(dict(n=n,s=s,arm='raw_'+arm,solver=nm,gap=gap(raw),feas=f/k,runs=k,T=T)); out.append(dict(n=n,s=s,arm='repair_'+arm,solver=nm,gap=gap(rep),feas=1.,runs=k,T=T))
    if which=='main':
        out.append(dict(n=n,s=s,arm='greedy',solver='Greedy',gap=gap(p.f(g)),feas=1.,milp_t=mt)); out.append(dict(n=n,s=s,arm='staying',solver='Stay-put',gap=gap(p.f(p.cur)),feas=1.))
        nx=p.A*p.B; r0=np.random.default_rng(s); loop('random','Random',lambda k:np.concatenate([(r0.random(nx)<1/p.B),np.zeros(inst.n_core_vars-nx)]))
        for nm,fn in dict(SA=f_sa,Tabu=f_tabu,VNS=f_vns,GA=f_ga).items():
            for w,stt in (('cold',p.cur),('warm',g)): out.append(dict(n=n,s=s,arm='native_'+w,solver=nm,gap=gap(fn(p,np.random.default_rng(s),T,stt)[0]),feas=1.))
        Q0=build(inst,0.); Q1=build(inst,1.)-Q0
        for nm in ('SA','Tabu'):
            P=[PEN['stay']]
            def ad(k):
                bq=to_bqm(Q0+P[0]*Q1); ss=SimulatedAnnealingSampler().sample(bq,num_reads=1,seed=k) if nm=='SA' else TabuSampler().sample(bq,timeout=20,num_reads=1,seed=k); return [ss.first.sample[i] for i in range(len(Q0))]
            loop('adaptive',nm,ad,P)
    for bk in (('R','stay','staym') if which=='main' else ('stay',)):
        Q=build(inst,PEN[bk]); bqm=to_bqm(Q); N=len(Q); arr=lambda ss:np.array([ss.first.sample[i] for i in range(N)]); sa=SimulatedAnnealingSampler(); tb=TabuSampler()
        if which=='main':
            fns=dict(SA=lambda k:arr(sa.sample(bqm,num_reads=1,seed=k)),Tabu=lambda k:arr(tb.sample(bqm,timeout=20,num_reads=1,seed=k)),PT=lambda k:pt(Q,np.random.default_rng(k))[0],GA=lambda k:ga_solve(Q,np.random.default_rng(k),20,15)[0],ACO=lambda k:aco_solve(Q,np.random.default_rng(k),15,15)[0],PSO=lambda k:pso_solve(Q,np.random.default_rng(k),15,15)[0])
            for nm,fn in fns.items():
                if bk!='staym' or nm in ('SA','Tabu'): loop(bk,nm,fn)
            if bk=='stay':
                z0=encode(p,p.cur,Q,inst.n_core_vars); x,y=decode(z0[:inst.n_core_vars].astype(int),inst); assert is_feasible(x,y,inst) and abs(z0@np.triu(Q)@z0-(z0*0).sum()+0)<1e18
                ini=dimod.SampleSet.from_samples({i:int(z0[i]) for i in range(N)},'BINARY',energy=[bqm.energy({i:int(z0[i]) for i in range(N)})])
                m=B['m']; loop('warmQ','SA',lambda k:arr(sa.sample(bqm,num_reads=1,seed=k,initial_states=ini,beta_range=(3/m,300/m)))); loop('warmQ','Tabu',lambda k:arr(tb.sample(bqm,timeout=20,num_reads=1,seed=k,initial_states=ini)))
        else:
            loop('long','SA',lambda k:arr(sa.sample(bqm,num_reads=1,seed=k))); loop('long','SA, 20x sweeps',lambda k:arr(sa.sample(bqm,num_reads=1,num_sweeps=20000,seed=k))); loop('long','Tabu, 1 s restarts',lambda k:arr(tb.sample(bqm,timeout=1000,num_reads=1,seed=k)))
    return out
if __name__=='__main__':
    which=sys.argv[4]; sizes=[int(v) for v in sys.argv[3].split(',')]
    with Pool(int(sys.argv[5])) as pool: R=[r for c in pool.imap_unordered(cell,[(n,s,T,which) for n in sizes for s in range(NI)]) for r in c]
    json.dump(R,open(f'experiments/e3_{which}.json','w')); import pandas as pd; d=pd.DataFrame(R); d['hit']=d.gap.abs()<1e-4; d['found']=d.gap.notna()
    print(d.groupby(['arm','solver','n']).agg(med=('gap','median'),found=('found','mean'),hit=('hit','mean'),feas=('feas','mean')).round(2).unstack('n').to_string())
