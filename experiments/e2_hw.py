"""E2: hardware-facing analysis. (a) coefficient noise after auto-scaling, (b) chain strength on Zephyr Z6."""
import sys,json,numpy as np
sys.path.insert(0,'experiments'); sys.path.insert(0,'src')
from multiprocessing import Pool
from e1_bound import bounds,build
from lib import Prob
from inst import random_instance
from dmexclp_qubo import QUBOBuilder
from dmexclp_reference import decode,objective,is_feasible
from qubo_bruteforce import _bit_rows
import itertools
HR,JR=4.0,1.0   # Advantage2-style programmable ranges h in [-4,4], J in [-1,1]
SIG=(0.0,0.0025,0.005,0.01,0.02,0.04)
def ising(Q):
    Q=np.triu(Q); q=np.diag(Q); U=np.triu(Q,1); J=U/4; h=q/2+(U.sum(0)+U.sum(1))/4; return h,J
def exact(inst):
    p=Prob(inst); return max(p.f(np.array(a)) for a in itertools.product(range(p.B),repeat=p.A) if p.feas(np.array(a)))
def noise(seed):
    rng=np.random.default_rng([7,seed])
    while True:
        inst=random_instance(rng,int(rng.integers(2,4)),int(rng.integers(2,4)),int(rng.integers(1,3)),int(rng.integers(1,3)))
        if build(inst,1.).shape[0]<=16 and exact(inst)-Prob(inst).f(Prob(inst).cur)>1e-6: break
    B=bounds(inst); ex=exact(inst); n=inst.n_core_vars
    m=B['m']; P0=B['stay']-1e-3; Qs={'R':build(inst,B['R']),'C':build(inst,B['C']),'VL':build(inst,B['VL']),'unb':QUBOBuilder(inst).build_unbalanced()[0],'unbC':QUBOBuilder(inst).build_unbalanced(B['C'],B['C'])[0]}
    for e in (.001,.1,.25,.5,1.,2.): Qs[f'P0+{e}m']=build(inst,P0+e*m)
    triv=abs(ex-Prob(inst).f(Prob(inst).cur))<1e-9
    out={}
    for k,Q in Qs.items():
        h,J=ising(Q); N=len(h); sc=max(np.abs(h).max()/HR,np.abs(J).max()/JR); h=h/sc;J=J/sc
        S=2*_bit_rows(0,1<<N,N)-1
        E0=S@h+np.einsum('ij,ij->i',S@J,S)
        # energies of noise terms are recomputed for each draw
        for s in SIG:
            ok=fe=0; R=1 if s==0 else 10
            for r in range(R):
                e=E0
                if s>0:
                    dh=rng.normal(0,s*HR,N); dJ=np.triu(rng.normal(0,s*JR,(N,N)),1)*(J!=0)
                    e=E0+S@dh+np.einsum('ij,ij->i',S@dJ,S)
                z=((S[int(e.argmin())]+1)/2).astype(int); x,y=decode(z[:n],inst); f=is_feasible(x,y,inst); fe+=f
                ok+=bool(f and abs(objective(x,y,inst)-ex)<1e-6)
            out[f'{k}|{s}']=(ok/R,fe/R)
        obj=np.concatenate([(inst.demand[:,None]*inst.weights[None]).ravel(),(inst.mu*inst.tau).ravel()]); obj=obj[obj>0]
        out[f'{k}|dr']=float(sc/np.median(obj/2))   # full scale over a median objective field
    return out
def chain(args):
    n,seed=args
    import dwave_networkx as dnx,minorminer,dimod
    from dwave.embedding import embed_bqm,unembed_sampleset
    from dwave.embedding.chain_strength import uniform_torque_compensation as utc
    from dwave.samplers import SimulatedAnnealingSampler
    rng=np.random.default_rng([17,n,seed]); G=dnx.zephyr_graph(6)
    inst=random_instance(rng,n,n,2*n,2,rmin=1); B=bounds(inst); p=Prob(inst)
    from lib import solve_milp
    ex=solve_milp(p)[0]; nc=inst.n_core_vars; rows=[]
    Q0=build(inst,B['R']); ed=[(i,j) for i,j in zip(*np.nonzero(np.triu(Q0,1)))]
    emb=minorminer.find_embedding(ed,list(G.edges()),timeout=20,random_seed=1)
    if not emb: return [dict(n=n,seed=seed,emb=False)]
    for v in range(Q0.shape[0]):
        if v not in emb: return [dict(n=n,seed=seed,emb=False)]
    L=[len(c) for c in emb.values()]
    for b in ('R','staym'):
        Q=build(inst,B[b]); h,J=ising(Q); bqm=dimod.BQM.from_ising({i:h[i] for i in range(len(h))},{(i,j):J[i,j] for i,j in zip(*np.nonzero(J))})
        c0=utc(bqm)
        for m in (0.25,0.5,1.0,1.5,2.0):
            eb=embed_bqm(bqm,emb,G,chain_strength=m*c0)
            hm=max(abs(v) for v in eb.linear.values()); jm=max(abs(v) for v in eb.quadratic.values()); sc=max(hm/HR,jm/JR); eb.scale(1/sc)
            for v in list(eb.linear): eb.linear[v]+=rng.normal(0,.005*HR)
            for e in list(eb.quadratic): eb.quadratic[e]+=rng.normal(0,.005*JR)
            ss=SimulatedAnnealingSampler().sample(eb,num_reads=100,num_sweeps=1000,seed=1)
            un=unembed_sampleset(ss,emb,bqm,chain_break_fraction=True)
            Z=un.samples(sorted_by=None); f=o=0; best=-np.inf; rb=-np.inf
            for smp in Z:
                z=np.array([(smp[i]+1)//2 for i in range(len(h))]); x,y=decode(z[:nc],inst)
                rb=max(rb,p.f(p.repair(x)))
                if is_feasible(x,y,inst): f+=1; v=objective(x,y,inst); best=max(best,v); o+=abs(v-ex)<1e-6
            cm=float(inst.demand.sum()*inst.weights.sum())
            rows.append(dict(n=n,seed=seed,emb=True,qubits=sum(L),maxchain=max(L),bound=b,mult=m,cbf=float(un.record.chain_break_fraction.mean()),feas=f/100,opt=o/100,gap=None if best==-np.inf else (ex-best)/cm*100,gap_repair=(ex-rb)/cm*100,scale=float(sc)))
    return rows
if __name__=='__main__':
    with Pool(3) as pool:
        R=pool.map(noise,range(300),chunksize=5) if 'noise' in sys.argv else []
        agg={} if not R else {k:(np.mean([r[k] for r in R],axis=0).tolist() if not k.endswith('dr') else float(np.median([r[k] for r in R]))) for k in R[0]}
        C=[x for y in pool.imap_unordered(chain,[(n,s) for n in (2,3,4) for s in range(6)]) for x in y] if 'chain' in sys.argv else []
    json.dump(agg or C,open('experiments/e2_'+sys.argv[1]+'.json','w'),indent=1)
    if not C:
        for k,v in agg.items(): print(k,v)
        sys.exit()
    for k,v in agg.items(): print(k,v)
    import pandas as pd; d=pd.DataFrame(C); print(d.groupby('n').emb.mean()); d=d[d.emb]; print(d.groupby(['n','bound','mult'])[['qubits','maxchain','cbf','feas','opt','gap','gap_repair']].mean().round(3).to_string())
