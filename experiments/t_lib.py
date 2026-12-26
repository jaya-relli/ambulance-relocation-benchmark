import sys; sys.path.insert(0,'experiments')
from lib import *
import itertools
from dmexclp_instance import random_instance
from dmexclp_reference import brute_force_solve
rng=np.random.default_rng(1); bad=0
for t in range(40):
    inst=random_instance(rng,int(rng.integers(1,5)),int(rng.integers(2,5)),int(rng.integers(1,7)),int(rng.integers(1,4))); p=Prob(inst)
    ex=max(p.f(np.array(a)) for a in itertools.product(range(p.B),repeat=p.A) if p.feas(np.array(a)))
    m=solve_milp(p)[0]; st=p.cur.copy()
    rs=[fn(p,np.random.default_rng(t),.05,st) for fn in (f_sa,f_tabu,f_vns,f_ga)]
    assert all(p.feas(a) and abs(p.f(a)-v)<1e-9 for v,a in rs)
    if p.A*p.B+p.J*p.K<=14: assert abs(brute_force_solve(inst)[0]-ex)<1e-9
    if abs(m-ex)>1e-6: bad+=1; print(m,ex)
    if any(v>ex+1e-6 for v,_ in rs): print('over',rs,ex); bad+=1
print('bad',bad)
