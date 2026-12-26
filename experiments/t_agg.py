import sys; sys.path[:0]=['experiments','src']
from lib import *
from dmexclp_instance import random_instance
rng=np.random.default_rng(3); bad=0
for t in range(60):
    A=int(rng.integers(2,8));B=int(rng.integers(2,7)); inst=random_instance(rng,A,B,int(rng.integers(2,10)),int(rng.integers(1,4)))
    ss=rng.uniform(1,9,(B,B)); np.fill_diagonal(ss,0); inst.tau=ss[inst.cur_base]; p=Prob(inst,rng.integers(0,3,inst.n_zones))
    m=solve_milp(p)[0]; v,a=agg_milp(p); bad+= (abs(m-v)>1e-6) or not p.feas(a)
print('agg mismatches',bad)
