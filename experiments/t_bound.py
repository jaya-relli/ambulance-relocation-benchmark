"""Own check of the error bound (i) and of how good the maximizer of Q is for R>=3. All assignments enumerated; coverage objective, instance generator of the paper. usage: t_bound.py SEED N"""
import sys,numpy as np,itertools
from math import comb
def inst(r,n,varied):
    B=n;J=2*n; q=r.uniform(.05,.85) if varied else .3; K=int(r.integers(1,6)) if varied else 2; A=r.random((J,B))<min(.5,2.5/B)
    for j in range(J):
        if not A[j].any(): A[j,r.integers(B)]=True
    c0=r.integers(0,3,J) if varied else np.zeros(J,int); t=r.uniform(1,20,(n,B)); cur=r.integers(0,B,n); t[np.arange(n),cur]=0; return B,J,q,K,A.astype(int),c0,r.uniform(.5,5,J),t*.05,cur
def study(r,n,varied):
    B,J,q,K,A,c0,d,t,cur=inst(r,n,varied); w=(1-q)*q**np.arange(K); ph=np.r_[0,np.cumsum(w),np.full(n+5,w.sum())]
    X=np.array(list(itertools.product(range(B),repeat=n))); mv=X!=cur; cnt=c0+sum(A[:,X[:,a]].T for a in range(n)); n0=c0+sum(A[:,cur[a]] for a in range(n)); cost=sum(t[a,X[:,a]] for a in range(n)); G=ph[cnt]@d-cost-ph[n0]@d
    De=np.array([[A[:,b]-A[:,cur[a]] for b in range(B)] for a in range(n)])   # change of the counts by each move
    v=np.array([[(ph[n0+De[a,b]]-ph[n0])@d-t[a,b] for b in range(B)] for a in range(n)]); g=np.zeros((n,B,n,B))
    for a,b,a2,b2 in itertools.product(range(n),range(B),range(n),range(B)):
        if a<a2 and b!=cur[a] and b2!=cur[a2]: g[a,b,a2,b2]=(ph[n0+De[a,b]+De[a2,b2]]-ph[n0+De[a,b]]-ph[n0+De[a2,b2]]+ph[n0])@d
    Q=sum(v[a,X[:,a]] for a in range(n))+sum(g[a,X[:,a],a2,X[:,a2]] for a in range(n) for a2 in range(a+1,n)); s=sum(np.abs(De[a,X[:,a]]) for a in range(n)); k=mv.sum(1); ins=n0-c0; out=[]
    d3=lambda nu:ph[nu+3]-3*ph[nu+2]+3*ph[nu+1]-ph[nu]
    for R in (2,3,4,5):
        ok=k<=R; kap=np.array([max([abs(d3(nu)) for nu in range(max(0,n0[j]-min(R,ins[j])),n0[j]+min(R,n-ins[j])-2)]+[0.]) for j in range(J)]); bd=(np.array([comb(i,3) for i in range(n+1)])[s]*kap*d).sum(1); e=np.abs(G-Q)[ok]; i=np.where(ok,Q,-9e9).argmax(); out.append((R,(e-bd[ok]).max(),e.max(),bd[ok].max(),G[ok].max()-G[i]<1e-9,G[i]<-1e-9,ok.sum()))
    return out
if __name__=='__main__':
    r=np.random.default_rng(int(sys.argv[1])); N=int(sys.argv[2])
    for varied in (0,1):
        A=np.array([study(r,n,varied) for n in (5,6) for _ in range(N//2)],float)
        for i,R in enumerate((2,3,4,5)): z=A[:,i]; print('varied' if varied else 'paper ','R',R,'instances',len(z),'sets',int(z[:,6].sum()),'worst violation',f'{z[:,1].max():.1e}','max error median',np.median(z[:,2]).round(2),'S_Q optimal %',(z[:,4].mean()*100).round(1),'worse than staying %',(z[:,5].mean()*100).round(1),flush=True)
