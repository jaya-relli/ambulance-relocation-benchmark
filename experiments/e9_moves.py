"""E9: the same instances and generic QUBO solvers as E3, on the move encoding, without any repair step.
Each round builds the QUBO around the current solution, samples it, and applies the sampled moves if they are feasible and improve the true objective.
Rounds first allow as many moves as remain under the limit R (approximate for >2 moves); when that fails to improve, at most two (exact). Restart from stay-put until time T."""
import sys; ARGV=sys.argv[:]; sys.argv=sys.argv[:1]; sys.path[:0]=["experiments","src"]
from e3_solvers import *
from mq import prune,qubo,feasible
def build_at(p,a,big):
    """moves around assignment a; cost and the move limit always refer to the original stations p.cur"""
    A,B=p.A,p.B; home=p.cur; nm=int((a!=home).sum()); R=p.R; n0=p.c0+p.inc[a].sum(0); cum=np.r_[0,np.cumsum(p.inst.weights)]; g=lambda n:cum[np.clip(n,0,p.K).astype(int)]; d=np.asarray(p.inst.demand,float)
    mv=[(i,b) for i in range(A) for b in range(B) if b!=a[i]]; un=np.array([i for i,_ in mv]); D=np.array([p.inc[b]-p.inc[a[i]] for i,b in mv]); tau=p.inst.mu*np.asarray(p.inst.tau)
    dc=np.array([tau[i,b]-tau[i,a[i]] for i,b in mv]); dl=np.array([int(b!=home[i])-int(a[i]!=home[i]) for i,b in mv]); g0=g(n0)@d; s=g(n0+D)@d-g0; W=(g(n0+D[:,None]+D[None])@d)-g0-s[:,None]-s[None]; v=s-dc; r=2
    if big and R-nm>=3: r=R-nm
    elif nm+2>R: # exact treatment of the limit on sets of at most two moves
        Lb=np.abs(v).max()+np.abs(W).max(); bad1=nm+dl>R; pair=v[:,None]+v[None]+W; bad2=nm+dl[:,None]+dl[None]>R; v=np.where(bad1,-Lb,v); pair=np.where(bad2,-2*Lb,pair); W=pair-v[:,None]-v[None]
    W=np.where(un[:,None]==un[None],0.,W); return dict(mv=mv,v=v,W=W,un=un,R=r,A=A,D=D)
def climb(p,solve,rng,t_end,st):
    a=p.cur.copy(); f=p.f(a); big=True
    while time.perf_counter()<t_end:
        m=build_at(p,a,big); m=prune(m)
        if st.get('v0') is None: st['v0']=len(m['mv'])
        if len(m['mv'])==0:
            if big: big=False; continue
            break
        x=np.asarray(solve(m,rng)).astype(int); st['q']=st.get('q',0)+1; ok=feasible(m,x); st['ok']=st.get('ok',0)+ok; imp=False
        if ok:
            b=a.copy(); [b.__setitem__(m['mv'][i][0],m['mv'][i][1]) for i in np.flatnonzero(x[:len(m['mv'])])]
            if (b!=p.cur).sum()<=p.R:
                fb=p.f(b)
                if fb>f+1e-9: a,f,imp=b,fb,True
        if imp: big=True
        elif big and m['R']>2: big=False
        else: break
    return f
def exact_pairs(m,rng):
    M=len(m['mv']); G=m['v'][:,None]+m['v'][None]+m['W']; G[m['un'][:,None]==m['un'][None]]=-1e18; x=np.zeros(M,int); i=int(m['v'].argmax()); i2=divmod(int(G.argmax()),M)
    if G.max()>max(m['v'][i],0): x[list(i2)]=1
    elif m['v'][i]>0: x[i]=1
    return x
def rand_moves(m,rng,k=200):
    M=len(m['mv']); I=rng.integers(0,M,(k,2)); val=np.where(I[:,0]==I[:,1],m['v'][I[:,0]],m['v'][I].sum(1)+m['W'][I[:,0],I[:,1]]); val[(I[:,0]!=I[:,1])&(m['un'][I[:,0]]==m['un'][I[:,1]])]=-1e18; x=np.zeros(M,int)
    if val.max()>0: x[I[val.argmax()]]=1
    return x
sa,tb=SimulatedAnnealingSampler(),TabuSampler()
def q_(fn): return lambda m,rng: fn(qubo(m)[0],int(rng.integers(1<<30)))
arr=lambda ss,N:np.array([ss.first.sample[i] for i in range(N)])
SOL=dict(SA=q_(lambda Q,s:arr(sa.sample(to_bqm(Q),num_reads=5,num_sweeps=300,seed=s),len(Q))),Tabu=q_(lambda Q,s:arr(tb.sample(to_bqm(Q),timeout=20,num_reads=1,seed=s),len(Q))),PT=q_(lambda Q,s:pt(Q,np.random.default_rng(s))[0]),
 GA=q_(lambda Q,s:ga_solve(Q,np.random.default_rng(s),20,15)[0]),ACO=q_(lambda Q,s:aco_solve(Q,np.random.default_rng(s),15,15)[0]),PSO=q_(lambda Q,s:pso_solve(Q,np.random.default_rng(s),15,15)[0]),Random=rand_moves,Pairs=exact_pairs)
def cell9(a):
    n,s,T=a; inst,p,B,cm,ex,mt=setup(n,s); out=[]; full=len(build(inst,1.))
    for nm,fn in SOL.items():
        rng=np.random.default_rng([31,n,s]); t0=time.perf_counter(); best=-np.inf; st={}; k=0; first=None; th=None
        while time.perf_counter()-t0<T:
            f=climb(p,fn,rng,t0+T,st); k+=1; first=f if first is None else first; t1=time.perf_counter()-t0
            if f>best: best=f
            if ex-best<1e-6*cm: th=t1; break   # optimum reached: stop the clock
            if nm=='Pairs': break
        out.append(dict(n=n,s=s,solver=nm,gap=float((ex-best)/cm*100),first=float((ex-first)/cm*100),climbs=k,qubos=st.get('q',0),feas=st.get('ok',0)/max(1,st.get('q',0)),v0=st.get('v0'),slackvars=full,tth=th,R=int(inst.R_max),stay=float((ex-p.f(p.cur))/cm*100)))
    return out
if __name__=='__main__':
    sizes=[int(v) for v in ARGV[1].split(',')]; tag=ARGV[3]
    with Pool(int(ARGV[2])) as pool: R=[r for c in pool.imap_unordered(cell9,[(n,s,2.) for n in sizes for s in range(10)]) for r in c]
    json.dump(R,open(f'experiments/e9_{tag}.json','w')); import pandas as pd; d=pd.DataFrame(R); d['hit']=d.gap.abs()<1e-4
    print(d.groupby(['solver','n']).agg(hit=('hit','mean'),med=('gap','median'),mx=('gap','max'),feas=('feas','mean'),tth=('tth','median')).round(3).unstack('n').to_string()); print(d[d.solver=='SA'].groupby('n')[['v0','slackvars','R','stay']].median().to_string())
