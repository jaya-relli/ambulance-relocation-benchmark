from pol import *
import time
# fast_ls equals lib.ls_vnd value, and mode=full reproduces the old near-optimal policy
rng=np.random.default_rng(0); from inst import random_instance; bad=0
for s in range(200):
    n=int(rng.integers(3,10)); i=random_instance(rng,n,n,2*n,3,rmin=1); D=rng.uniform(1,20,(n,n)); np.fill_diagonal(D,0); i.tau=D[i.cur_base]; c0=rng.integers(0,3,2*n).astype(float)*(rng.random()<.5); p=lib.Prob(i,c0); a=fast_ls(p.cur,p.cost,p.inc,p.d,p.c0,p.cum,p.K,p.R); e,_=lib.ls_vnd(p,p.cur.copy()); bad+=(not p.feas(a)) or abs(p.f(a)-e)>1e-7
print('mismatch',bad,'of 200')
S=L('sf'); f=S['scale']; n=20000; r=np.random.default_rng(1000); dd,sv=draw(S,r,n); T=S['T0']*f; SS=S['SS']*f
a0=(S['times'][:n],S['zones'][:n],dd,sv,S['bases'],T,SS.tolist())
base=simulate(*a0)[0].mean()
for nm,pl in (('stay-start exact',policy(S,1e-4,.05,tau=SS)),('milp',make_policy(S,mu=1e-4,rfrac=.05,tau=SS,solver='milp')),('greedy-start old',make_policy(S,mu=1e-4,rfrac=.05,tau=SS,solver='ls'))):
    n2=8000; b=(S['times'][:n2],S['zones'][:n2],dd[:n2],sv[:n2],S['bases'],T,SS.tolist()); bb=simulate(*b)[0].mean(); st=[]
    t=time.time(); x=simulate(*b,pl); print(nm,round((1-x[0].mean()/bb)*100,3),'%',x[1],'trips',round(time.time()-t,1),'s',flush=True)
