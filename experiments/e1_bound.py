"""E1: penalty bounds on corrected instances. R: global; C: C_max+eps; stay: C_max-F(stay)+eps; warm: same with greedy; VL: largest objective change of one bit flip (not guaranteed)."""
import sys,json,itertools,numpy as np
from multiprocessing import Pool
sys.path[:0]=['experiments','src']
from inst import random_instance
from dmexclp_qubo import QUBOBuilder
from dmexclp_reference import decode,objective,is_feasible
from qubo_bruteforce import brute_force_ground_state
import lib
EPS=1e-3
def bounds(inst):
    p=lib.Prob(inst); cm=float(inst.demand.sum()*inst.weights.sum()); fs=p.f(p.cur); g=lib.greedy(p); fg=p.f(g) if p.feas(g) else -np.inf; m=float(max((inst.demand[:,None]*inst.weights[None]).max(),(inst.mu*inst.tau).max()))
    return dict(R=QUBOBuilder(inst).penalty_bound(),C=cm+EPS,stay=cm-fs+EPS,staym=cm-fs+m,warm=cm-max(fs,fg)+EPS,VL=m+EPS,m=m)
def build(inst,P):
    b=QUBOBuilder(inst); b.penalty_bound=lambda:P; return b.build_slack()[0]
def one(seed):
    rng=np.random.default_rng([12345,seed]); inst=random_instance(rng,int(rng.integers(1,4)),int(rng.integers(2,4)),int(rng.integers(1,3)),int(rng.integers(1,3)))
    B=bounds(inst); n=inst.n_core_vars; p=lib.Prob(inst); best=max(p.f(np.array(a)) for a in itertools.product(range(p.B),repeat=p.A) if p.feas(np.array(a)))
    def ok(P):
        _,z=brute_force_ground_state(build(inst,P)); x,y=decode(z[:n],inst); f=is_feasible(x,y,inst); return bool(f and abs(objective(x,y,inst)-best)<1e-6),bool(f)
    r={'B':B,'nvar':build(inst,1.).shape[0],'stayopt':bool(best-p.f(p.cur)<1e-9)}
    for k in ('R','C','stay','staym','warm','VL'): r['ok_'+k],r['fe_'+k]=ok(B[k])
    _,_,l1,l2=QUBOBuilder(inst).build_unbalanced(); 
    for nm,lam in (('unbR',None),('unbC',B['C'])):
        Q=QUBOBuilder(inst).build_unbalanced(lam,lam)[0]; _,z=brute_force_ground_state(Q); x,y=decode(z[:n],inst); r['ok_'+nm]=bool(is_feasible(x,y,inst) and abs(objective(x,y,inst)-best)<1e-6)
    for f in (.75,.5,.25,.1,.05):
        for k in ('R','C','stay'): r[f'ok_{k}_{f}']=ok(f*B[k])[0]
    return r
if __name__=='__main__':
    N=int(sys.argv[1])
    with Pool(6) as p: R=p.map(one,range(N),chunksize=5)
    out={k:sum(r[k] for r in R) for k in R[0] if k[:3] in('ok_','fe_')}; nt=[r for r in R if not r['stayopt']]
    out.update(N=N,n_nontrivial=len(nt),max_nvar=max(r['nvar'] for r in R)); out['nontriv']={k:sum(r[k] for r in nt) for k in R[0] if k[:3]=='ok_'}
    for k in ('C','stay','staym','warm','VL'):
        for nm,S in (('all',R),('nontriv',nt)): x=np.array([r['B'][k]/r['B']['R'] for r in S]); out[f'ratio_{k}_{nm}']=[float(v) for v in (np.median(x),x.mean(),x.max())]
    json.dump(out,open('experiments/e1_bound.json','w'),indent=1); print(json.dumps({k:v for k,v in out.items()}))
