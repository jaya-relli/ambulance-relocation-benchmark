"""Move encoding: a QUBO whose binary variables are relocations (a,b), b != cur(a), built around the current deployment.
gain(S) for |S|<=2 is reproduced exactly; no coverage or slack bits except ceil(log2 R) bits for the move limit (none if R=1 or R>=|A|)."""
import sys,itertools,numpy as np
sys.path[:0]=['experiments','src']
def build_moves(inst,c0=None,prune=True):
    A,B,J,K=inst.n_ambulances,inst.n_bases,inst.n_zones,inst.K; inc=np.zeros((B,J))
    for j,s in enumerate(inst.coverage_sets): inc[list(s),j]=1
    cur=np.asarray(inst.cur_base); n0=(np.zeros(J) if c0 is None else c0)+inc[cur].sum(0); cum=np.r_[0,np.cumsum(inst.weights)]; g=lambda n:cum[np.clip(n,0,K).astype(int)]
    mv=[(a,b) for a in range(A) for b in range(B) if b!=cur[a]]; D=np.array([inc[b]-inc[cur[a]] for a,b in mv]); d=np.asarray(inst.demand,float); un=np.array([a for a,_ in mv])
    v=np.array([d@(g(n0+x)-g(n0)) for x in D])-inst.mu*np.array([inst.tau[a,b] for a,b in mv])
    M=len(mv); W=np.zeros((M,M)); f=lambda x:(g(n0+x)-g(n0))@d; s1=np.array([f(x) for x in D])
    for i in range(M): W[i]=(g(n0+D[i]+D)-g(n0))@d-s1[i]-s1
    W[un[:,None]==un[None]]=0.; return dict(mv=mv,v=v,W=W,un=un,R=inst.R_max,A=A,n0=n0,D=D)
def prune(m):
    """drop a move if even its best partners cannot make it worthwhile: v + sum of the R-1 largest positive interactions with distinct other units <= 0"""
    keep=np.arange(len(m['mv']))
    while True:
        v,W,un=m['v'][keep],m['W'][np.ix_(keep,keep)],m['un'][keep]; U=np.unique(un)
        if len(keep)==0: break
        X=np.stack([np.where(un[None]==a,W,0).max(1).clip(0) for a in U],1); u=v+np.sort(X,1)[:,::-1][:,:max(0,m['R']-1)].sum(1); k=u>1e-12
        if k.all(): break
        keep=keep[k]
    return dict(m,mv=[m['mv'][i] for i in keep],v=m['v'][keep],W=m['W'][np.ix_(keep,keep)],un=m['un'][keep],D=m['D'][keep])
def qubo(m,eps=1e-3):
    """returns upper-triangular Q (minimise), number of slack bits, penalty. P > largest possible marginal gain of any move, so removing a surplus move always lowers the energy."""
    v,W,un,R=m['v'],m['W'],m['un'],m['R']; M=len(v); u=v+W.clip(0).sum(1); P=max(0,u.max() if M else 0)+eps
    lim=R<len(np.unique(un)); nb=int(np.ceil(np.log2(R))) if lim and R>1 else 0; wt=[]; left=R-1
    for i in range(nb): b=min(2**i,left); wt.append(b); left-=b
    Q=np.zeros((M+nb,M+nb)); Q[:M,:M]=-np.triu(W,1); Q[np.arange(M),np.arange(M)]=-v; same=np.triu(un[:,None]==un[None],1); Q[:M,:M][same]+=P
    if lim: # P*(s-t)(s-t-1)/2 with s = number of moves and t = slack value in 0..R-1
        c=np.r_[np.ones(M),-np.array(wt,float)]; Z=np.outer(c,c)*P; Q+=np.triu(Z,1); Q[np.arange(M+nb),np.arange(M+nb)]+=P*(c*c-c)/2
    return Q,nb,P
def feasible(m,x): s=np.flatnonzero(x[:len(m['mv'])]); return len(s)<=m['R'] and len(set(m['un'][s]))==len(s)
