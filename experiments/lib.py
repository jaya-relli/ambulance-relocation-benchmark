"""Shared: exact MILP (HiGHS), assignment-encoded feasible-by-construction search, repair decoder."""
import sys, time, numpy as np
sys.path.insert(0,'src')
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix
def incidence(cs,B,J):
    M=np.zeros((B,J))
    for j in range(J): M[np.asarray(cs[j],int),j]=1
    return M
class Prob:
    """assignment view: s in B^A, cost mu*tau, coverage counts with baseline c0, cap Rmax."""
    def __init__(s,inst,c0=None,inc=None):
        s.inst=inst; s.A,s.B,s.J,s.K=inst.n_ambulances,inst.n_bases,inst.n_zones,inst.K
        s.inc=incidence(inst.coverage_sets,s.B,s.J) if inc is None else inc.astype(float)
        s.c0=np.zeros(s.J) if c0 is None else c0.astype(float)
        s.cum=np.concatenate([[0],np.cumsum(inst.weights)]); s.cost=inst.mu*inst.tau; s.cur=np.asarray(inst.cur_base); s.R=inst.R_max; s.d=inst.demand
    def f_counts(s,c): return s.d@s.cum[np.minimum(c,s.K).astype(int)]
    def f(s,a):
        return s.f_counts(s.c0+s.inc[a].sum(0))-s.cost[np.arange(s.A),a].sum()
    def feas(s,a): return (a!=s.cur).sum()<=s.R
    def repair(s,x,rng=None):
        """map any binary x (A x B) to a feasible assignment: argmax/one-hot fix, then cancel worst moves until cap holds."""
        a=np.empty(s.A,int)
        for i in range(s.A):
            on=np.flatnonzero(x[i])
            if len(on)==0: a[i]=s.cur[i]
            elif len(on)==1: a[i]=on[0]
            else: a[i]=on[np.argmin(s.cost[i,on])]
        return s.cap(a)
    def cap(s,a):
        a=a.copy()
        while (a!=s.cur).sum()>s.R:
            m=np.flatnonzero(a!=s.cur); c=s.c0+s.inc[a].sum(0); best=None
            for i in m:
                v=s.f_counts(c-s.inc[a[i]]+s.inc[s.cur[i]])+s.cost[i,a[i]]-s.cost[i,s.cur[i]]
                if best is None or v>best[0]: best=(v,i)
            a[best[1]]=s.cur[best[1]]
        return a
    def best_reloc(s,a,tabu=None,it=0,best=-np.inf):
        """best single-unit reassignment (vectorised over A x B), honouring the cap."""
        c=s.c0+s.inc[a].sum(0); nm=(a!=s.cur).sum(); bv,bi,bb=-np.inf,-1,-1; f0c=s.cost[np.arange(s.A),a].sum()
        for i in range(s.A):
            c1=c-s.inc[a[i]]; k=np.minimum(c1,s.K).astype(int); k2=np.minimum(c1+1,s.K).astype(int)
            base=s.d@s.cum[k]; v=base+s.inc@(s.d*(s.cum[k2]-s.cum[k]))-(f0c-s.cost[i,a[i]]+s.cost[i])
            v[a[i]]=-np.inf
            if nm-(a[i]!=s.cur[i])>=s.R:
                keep=v[s.cur[i]]; v[:]=-np.inf
                if a[i]!=s.cur[i]: v[s.cur[i]]=keep
            if tabu is not None:
                v=np.where((tabu[i]>it)&(v<=best+1e-9),-np.inf,v)
            b=int(np.argmax(v))
            if v[b]>bv: bv,bi,bb=v[b],i,b
        return bv,bi,bb
def solve_milp(p,tl=60):
    A,B,J,K=p.A,p.B,p.J,p.K; nx=A*B; n=nx+J*K; w=p.inst.weights
    c=np.concatenate([p.cost.ravel(),-(p.d[:,None]*w[None]).ravel()])
    r,cc,v,lo,hi=[],[],[],[],[]; row=0
    for a in range(A): r+= [row]*B; cc+=list(range(a*B,a*B+B)); v+=[1]*B; lo.append(1);hi.append(1);row+=1
    for j in range(J):
        bs=np.flatnonzero(p.inc[:,j])
        for a in range(A): r+=[row]*len(bs); cc+=list(a*B+bs); v+=[1]*len(bs)
        r+=[row]*K; cc+=list(range(nx+j*K,nx+j*K+K)); v+=[-1]*K; lo.append(-p.c0[j]);hi.append(np.inf);row+=1
        for k in range(K-1): r+=[row]*2; cc+=[nx+j*K+k,nx+j*K+k+1]; v+=[1,-1]; lo.append(0);hi.append(np.inf);row+=1
    r+=[row]*A; cc+=[a*B+p.cur[a] for a in range(A)]; v+=[1]*A; lo.append(A-p.R);hi.append(np.inf);row+=1
    integ=np.ones(n)
    t=time.perf_counter()
    res=milp(c,constraints=LinearConstraint(coo_matrix((v,(r,cc)),shape=(row,n)).tocsr(),lo,hi),integrality=integ,bounds=Bounds(0,1),options=dict(time_limit=tl,mip_rel_gap=1e-6))
    dt=time.perf_counter()-t
    if res.x is None: return None,None,res.status,dt
    a=res.x[:nx].reshape(A,B).argmax(1); return p.f(a),a,res.status,dt
def greedy(p):
    c=p.c0.copy(); a=p.cur.copy(); used=0
    for i in np.argsort(-p.inst.tau[np.arange(p.A),p.cur]):
        k=np.minimum(c,p.K).astype(int);k2=np.minimum(c+1,p.K).astype(int)
        v=p.inc@(p.d*(p.cum[k2]-p.cum[k]))-p.cost[i]
        b=int(np.argmax(v)) if used<p.R else p.cur[i]
        a[i]=b; used+= b!=p.cur[i]; c=c+p.inc[b]
    return a
def rand_feas(p,rng):
    a=p.cur.copy(); m=rng.integers(0,p.R+1); i=rng.permutation(p.A)[:m]; a[i]=rng.integers(0,p.B,m); return a
def neigh(p,a,rng,k=1):
    b=a.copy()
    for _ in range(k):
        i=rng.integers(p.A)
        if (b!=p.cur).sum()>=p.R and b[i]==p.cur[i]:
            m=np.flatnonzero(b!=p.cur)
            if len(m)==0: return b
            q=rng.choice(m); b[q]=p.cur[q]
        b[i]=rng.integers(p.B)
    return b if p.feas(b) else p.cap(b)
def f_sa(p,rng,T,start):
    t0=time.perf_counter(); a=start.copy(); e=p.f(a); best,be=a.copy(),e; n=0
    s=[abs(p.f(neigh(p,a,rng))-e) for _ in range(20)]; Th=max(np.mean(s),1e-6); Tl=Th*1e-3
    while (el:=time.perf_counter()-t0)<T:
        temp=Th*(Tl/Th)**(el/T)
        for _ in range(20):
            b=neigh(p,a,rng); eb=p.f(b); n+=1
            if eb>=e or rng.random()<np.exp((eb-e)/temp):
                a,e=b,eb
                if e>be: best,be=a.copy(),e
    return be,best
def f_tabu(p,rng,T,start):
    t0=time.perf_counter(); a=start.copy(); best,be=a.copy(),p.f(a); tb=np.zeros((p.A,p.B)); it=0
    while time.perf_counter()-t0<T:
        it+=1; v,i,b=p.best_reloc(a,tb,it,be)
        if i<0 or v==-np.inf: a=rand_feas(p,rng); tb[:]=0; continue
        tb[i,a[i]]=it+rng.integers(3,3+max(2,p.A)); a[i]=b
        if v>be+1e-12: best,be=a.copy(),v
    return be,best
def f_vns(p,rng,T,start):
    t0=time.perf_counter()
    def ls(a):
        e=p.f(a)
        while time.perf_counter()-t0<T:
            v,i,b=p.best_reloc(a)
            if v<=e+1e-12: break
            a[i]=b; e=v
        return a,e
    best,be=ls(start.copy()); k=1
    while time.perf_counter()-t0<T:
        a,e=ls(neigh(p,best,rng,k))
        if e>be+1e-12: best,be,k=a.copy(),e,1
        else: k=k%min(4,p.A)+1
    return be,best
def f_ga(p,rng,T,start,N=30,pm=None):
    t0=time.perf_counter(); pm=pm or 1/p.A
    P=[start.copy()]+[rand_feas(p,rng) for _ in range(N-1)]; E=np.array([p.f(a) for a in P])
    while time.perf_counter()-t0<T:
        new=[P[int(E.argmax())].copy()]
        while len(new)<N:
            q=rng.integers(0,N,4); u=P[q[0]] if E[q[0]]>E[q[1]] else P[q[1]]; v=P[q[2]] if E[q[2]]>E[q[3]] else P[q[3]]
            c=np.where(rng.random(p.A)<.5,u,v); m=rng.random(p.A)<pm; c=np.where(m,rng.integers(0,p.B,p.A),c)
            m2=rng.random(p.A)<pm/2; c=np.where(m2,p.cur,c); new.append(p.cap(c))
        P=new;E=np.array([p.f(a) for a in P])
    i=int(E.argmax()); return E[i],P[i]
def ls_vnd(p,a):
    """steepest local search over single reassignments (joint objective)."""
    e=p.f(a)
    while True:
        v,i,b=p.best_reloc(a)
        if v<=e+1e-9: return e,a
        a[i]=b; e=v
def agg_milp(p,tl=20):
    """Exact, aggregated over identical units: flow z[o,b] from occupied origin o to base b."""
    org,cnt=np.unique(p.cur,return_counts=True); O=len(org); B,J,K=p.B,p.J,p.K
    first=[np.flatnonzero(p.cur==o)[0] for o in org]; C=p.cost[first]
    act=np.flatnonzero(p.d>0); act=act[p.c0[act]<K]; w=p.inst.weights; Kv=[(j,k) for j in act for k in range(int(p.c0[j]),K)]
    nz=O*B; n=nz+len(Kv); c=np.concatenate([C.ravel(),[-p.d[j]*w[k] for j,k in Kv]])
    r=[];cc=[];v=[];lo=[];hi=[];row=0
    for i in range(O): r+=[row]*B;cc+=range(i*B,i*B+B);v+=[1]*B;lo.append(cnt[i]);hi.append(cnt[i]);row+=1
    pos={}
    for m,(j,k) in enumerate(Kv): pos.setdefault(j,[]).append(nz+m)
    for j,ms in pos.items():
        bs=np.flatnonzero(p.inc[:,j])
        for i in range(O): r+=[row]*len(bs);cc+=list(i*B+bs);v+=[1]*len(bs)
        r+=[row]*len(ms);cc+=ms;v+=[-1]*len(ms);lo.append(0);hi.append(np.inf);row+=1
    r+=[row]*O;cc+=[i*B+org[i] for i in range(O)];v+=[1]*O;lo.append(p.A-p.R);hi.append(np.inf);row+=1
    ub=np.concatenate([np.repeat(cnt,B),np.ones(len(Kv))])
    integ=np.concatenate([np.ones(nz),np.zeros(len(Kv))])  # y integral automatically (decreasing weights, integer coverage)
    res=milp(c,constraints=LinearConstraint(coo_matrix((v,(r,cc)),shape=(row,n)).tocsr(),lo,hi),integrality=integ,bounds=Bounds(0,ub),options=dict(time_limit=tl,mip_rel_gap=1e-7))
    if res.x is None: return -np.inf,p.cur
    z=np.round(res.x[:nz]).astype(int).reshape(O,B); a=p.cur.copy()
    for i,o in enumerate(org):
        us=np.flatnonzero(p.cur==o); dest=np.repeat(np.arange(B),z[i]); dest=np.concatenate([dest[dest==o],dest[dest!=o]]); a[us]=dest
    return p.f(a),a
