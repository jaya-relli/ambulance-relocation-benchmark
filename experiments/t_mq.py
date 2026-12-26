from mq import *
from inst import random_instance
from lib import *
from e1_bound import build
ok=tot=0; inex=[]; nv=[]; nv0=[]; two=0; gapq=[]
def enum(Q):
    n=len(Q); Z=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(float); E=np.einsum('ij,ij->i',Z@Q,Z); i=E.argmin(); return Z[i],E[i]
feas=0
for s in range(400):
    rng=np.random.default_rng([91,s]); n=int(rng.integers(2,5)); inst=random_instance(rng,n,n,2*n,2,rmin=1); p=Prob(inst); ex=solve_milp(p,60)[0]; m0=build_moves(inst); m=prune(m0); Q,nb,P=qubo(m); nv.append(len(Q)); nv0.append(len(m0['mv']))
    if len(Q)>18: continue
    x,E=enum(Q) if len(Q) else (np.zeros(0),0.); f=feasible(m,x); feas+=f; a=np.array(inst.cur_base).copy()
    for i in np.flatnonzero(x[:len(m['mv'])]): a[m['mv'][i][0]]=m['mv'][i][1]
    tot+=1; F=p.f(a); cm=inst.demand.sum()*inst.weights.sum(); gapq.append((inst.R_max,(ex-F)/cm*100)); 
    if inst.R_max<=2: two+=1; assert abs(F-ex)<1e-6 and abs(-E+p.f(p.cur)-ex)<1e-6
g=np.array(gapq); print('instances',tot,'feasible minimiser',feas,'R<=2:',two,'all exact; R>2: exact share',np.mean(abs(g[g[:,0]>2,1])<1e-6),'mean gap',g[g[:,0]>2,1].mean(),'max',g[:,1].max(),'n',(g[:,0]>2).sum(),'vars pruned/all median',np.median(nv),np.median(nv0))
