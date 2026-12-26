"""E11: move encoding on the E1 and E2 instances (exactness, noise), minor embedding, and city-scale decisions of the response-time policy.
usage: e11_enc.py <exact|noise|embed|city> <procs>"""
import sys; ARG=sys.argv[:]; sys.argv=sys.argv[:1]; sys.path[:0]=['experiments','src']
from mq import *
import json,time,itertools
from multiprocessing import Pool
def enumq(Q,k=None):
    n=len(Q); Z=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(float); return Z,np.einsum('ij,ij->i',Z@Q,Z)
def ex1(seed):
    from inst import random_instance; import lib
    rng=np.random.default_rng([12345,seed]); inst=random_instance(rng,int(rng.integers(1,4)),int(rng.integers(2,4)),int(rng.integers(1,3)),int(rng.integers(1,3))); p=lib.Prob(inst); best=max(p.f(np.array(a)) for a in itertools.product(range(p.B),repeat=p.A) if p.feas(np.array(a)))
    m0=build_moves(inst); out=dict(R=int(inst.R_max),nontriv=bool(best-p.f(p.cur)>1e-9))
    for nm,m in (('all',m0),('pruned',prune(m0))):
        if inst.R_max==0: m=dict(m,mv=[],v=m['v'][:0],W=m['W'][:0,:0],un=m['un'][:0])
        Q,nb,P=qubo(m) if len(m['mv']) else (np.zeros((0,0)),0,0.); 
        if len(Q): Z,E=enumq(Q); x=Z[E.argmin()]
        else: x=np.zeros(0)
        a=p.cur.copy(); [a.__setitem__(*m['mv'][i]) for i in np.flatnonzero(x[:len(m['mv'])])]; out[nm]=dict(n=len(Q),feas=bool(feasible(m,x)) if len(x) else True,exact=bool(abs(p.f(a)-best)<1e-6 and p.feas(a)),P=float(P))
    return out
def noise1(seed):
    from e2_hw import random_instance,exact,ising,SIG,HR,JR; from e1_bound import build; from lib import Prob
    rng=np.random.default_rng([7,seed])
    while True:
        inst=random_instance(rng,int(rng.integers(2,4)),int(rng.integers(2,4)),int(rng.integers(1,3)),int(rng.integers(1,3)))
        if build(inst,1.).shape[0]<=16 and exact(inst)-Prob(inst).f(Prob(inst).cur)>1e-6: break
    p=Prob(inst); ex=exact(inst); out=dict(R=int(inst.R_max)); r2=np.random.default_rng([8,seed])
    for nm,m in (('all',build_moves(inst)),('pruned',prune(build_moves(inst)))):
        Q,nb,P=qubo(m,eps=.1*float(np.abs(m['v']).max())); h,J=ising(Q); N=len(h); sc=max(np.abs(h).max()/HR,np.abs(J).max()/JR); h,J=h/sc,J/sc; Z,_=enumq(Q); S=2*Z-1; E0=S@h+np.einsum('ij,ij->i',S@J,S); out[nm+'|n']=N
        for s in SIG:
            ok=fe=0; T=1 if s==0 else 10
            for _ in range(T):
                e=E0
                if s>0: e=E0+S@r2.normal(0,s*HR,N)+np.einsum('ij,ij->i',S@(np.triu(r2.normal(0,s*JR,(N,N)),1)*(J!=0)),S)
                x=Z[int(e.argmin())]; f=feasible(m,x); fe+=f; a=p.cur.copy()
                if f: [a.__setitem__(*m['mv'][i]) for i in np.flatnonzero(x[:len(m['mv'])])]
                ok+=bool(f and abs(p.f(a)-ex)<1e-6)
            out[f'{nm}|{s}']=(ok/T,fe/T)
    return out
def embed(a):
    n,s=a; import dwave_networkx as dnx,minorminer; from e3_solvers import setup,build; from e9_moves import build_at
    inst,p,B,cm,ex,_=setup(n,s); out=[]
    for nm,Q in (('slack',build(inst,B['stay'])),('move',qubo(prune(build_at(p,p.cur,True)))[0])):
        N=len(Q); ed=[(int(i),int(j)) for i,j in zip(*np.nonzero(np.triu(Q,1)))]; row=dict(n=n,s=s,enc=nm,vars=N,couplers=len(ed))
        for z in (6,12):
            G=dnx.zephyr_graph(z); emb=minorminer.find_embedding(ed,list(G.edges()),timeout=20,random_seed=1) if ed else {i:[i] for i in range(N)}; L=[len(c) for c in emb.values()]; row[f'Z{z}']=bool(emb) ; row[f'Z{z}q']=sum(L) or None; row[f'Z{z}c']=max(L,default=0) or None
        out.append(row)
    return out
def city_states(c,ne,rho=None):
    from e10 import pick; from e6 import L,draw,simulate; from rt import RT
    S=L(c); f=S['scale']; kw=pick('rt_tune_'+c)[0]; ttl=kw.pop('ttl'); r=RT(S,S['T0']*f,S['SS']*f,**kw); st=[]; dd,sv=draw(S,np.random.default_rng(5),len(S['times']))
    def rec(idle,t,asg): st.append((dict(idle),t,list(asg))); return r(idle,t,asg)
    simulate(S['times'],S['zones'],dd,sv,S['bases'],S['T0']*f,(S['SS']*f).tolist(),rec,60.,ttl); i=np.sort(np.random.default_rng(0).choice(len(st),ne,replace=False)); return r,[st[k] for k in i]
_R={}
def city1(a):
    c,(idle,t,asg)=a
    from e10 import pick; from e6 import L; from rt import RT; from e3_solvers import to_bqm; from dwave.samplers import SimulatedAnnealingSampler,TabuSampler
    if c not in _R: S=L(c); f=S['scale']; kw=pick('rt_tune_'+c)[0]; kw.pop('ttl'); _R[c]=RT(S,S['T0']*f,S['SS']*f,**kw)
    r=_R[c]; n=len(idle); h=(r.S['h0']+int((r.S['m0']+t)//60))%168; ic=np.bincount(list(idle.values()),minlength=r.B).astype(np.int32); fc=np.bincount(asg,minlength=r.B).astype(np.int32); lev=r.levels(ic,fc,n,len(asg),h); Rm=min(2,max(1,int(round(r.rho*n))))
    t0=time.perf_counter(); M,g=r.best(ic,fc,n,len(asg),h,Rm); tp=time.perf_counter()-t0; gp=g-r.thr*len(M)
    t0=time.perf_counter(); v=r.singles(ic,lev,h); mv=[(o,b,k) for o in np.flatnonzero(ic) for b in range(r.B) if b!=o for k in range(min(2,ic[o]))]; o_=np.array([m[0] for m in mv]); b_=np.array([m[1] for m in mv]); k_=np.array([m[2] for m in mv]); N=len(mv); G=np.full((N,N),0.); cache={}
    for i in range(N):
        key=(o_[i],b_[i])
        if key not in cache: cache[key]=r.seconds(ic,lev,h,int(o_[i]),int(b_[i]))[o_,b_]
        G[i]=cache[key]
    un=o_*2+k_; vv=v[o_,b_]-r.thr; W=G-r.thr*2-vv[:,None]-vv[None]; conf=un[:,None]==un[None]; W[conf]=0.; m=dict(mv=mv,v=vv,W=W,un=un,R=Rm,D=np.zeros((N,1))); tb_=time.perf_counter()-t0
    P2=np.where(conf,-1e18,G-2*r.thr); opt=max(0.,vv.max(),P2.max() if Rm>1 else 0.); q=prune(m); nq=len(q['mv']); out=dict(c=c,idle=n,R=Rm,vars_all=N,vars=nq,opt=float(opt),policy=float(gp),t_policy=tp*1e3,t_build=tb_*1e3,exact_steepest=bool(abs(opt-gp)<1e-9))
    if nq:
        Q,nb,P=qubo(q,eps=.1*float(np.abs(q['v']).max())); out['vars_q']=len(Q); bq=to_bqm(Q); out['couplers']=int((np.triu(Q,1)!=0).sum())
        for nm,ss in (('SA',lambda:SimulatedAnnealingSampler().sample(bq,num_reads=20,seed=1)),('Tabu',lambda:TabuSampler().sample(bq,timeout=200,num_reads=1,seed=1))):
            t0=time.perf_counter(); s=ss().first.sample; x=np.array([s[i] for i in range(len(Q))]); fe=feasible(q,x); I=np.flatnonzero(x[:nq]); val=q['v'][I].sum()+sum(q['W'][i,j] for i,j in itertools.combinations(I,2)); out[nm]=bool(fe and abs(val-opt)<1e-9); out[nm+'_f']=bool(fe); out['t_'+nm]=(time.perf_counter()-t0)*1e3
    else: out['vars_q']=0; out['couplers']=0; out['SA']=out['Tabu']=out['SA_f']=out['Tabu_f']=True
    return out
if __name__=='__main__':
    import pandas as pd
    m,Pn=ARG[1],int(ARG[2])
    with Pool(Pn) as pool:
        if m=='exact':
            R=pool.map(ex1,range(1000),chunksize=20); print('instances',len(R),{k:(sum(r[k]['exact'] for r in R),sum(r[k]['feas'] for r in R),int(np.median([r[k]['n'] for r in R])),max(r[k]['n'] for r in R)) for k in ('all','pruned')}); d=pd.DataFrame([dict(R=r['R'],nt=r['nontriv'],ex=r['pruned']['exact'],exall=r['all']['exact']) for r in R]); print(d.groupby('R').agg(['size','sum']).to_string())
        if m=='noise':
            R=pool.map(noise1,range(300),chunksize=5); from e2_hw import SIG
            for nm in ('all','pruned'): print(nm,'n median/max',np.median([r[nm+'|n'] for r in R]),max(r[nm+'|n'] for r in R),{s:np.mean([r[f'{nm}|{s}'] for r in R],0).round(3).tolist() for s in SIG}); q=[r for r in R if r['R']<=2]; print('  R<=2',len(q),{s:np.mean([r[f'{nm}|{s}'] for r in q],0).round(3).tolist() for s in SIG})
        if m=='embed':
            R=[x for y in pool.imap_unordered(embed,[(n,s) for n in (4,6,8,10,15) for s in range(4)]) for x in y]; print(pd.DataFrame(R).groupby(['enc','n'])[['vars','couplers','Z6','Z6q','Z6c','Z12','Z12q','Z12c']].mean().round(2).to_string())
        if m=='city':
            R=[]
            for c in ('sf','si'): R+=pool.map(city1,[(c,s) for s in city_states(c,60)[1]],chunksize=2)
            d=pd.DataFrame(R); print(d.groupby('c')[['idle','R','vars_all','vars','vars_q','couplers','exact_steepest','SA','Tabu','SA_f','Tabu_f','t_policy','t_build','t_SA','t_Tabu']].agg(['mean','max']).T.round(3).to_string()); d['loss']=(d.opt-d.policy); print('no move optimal',d.groupby('c').opt.apply(lambda x:(x<=1e-12).mean()).to_dict(),'max loss of steepest (min)',d.loss.max(),'relative',(d.loss/d.opt.where(d.opt>0)).max(),d.groupby('c').vars.median().to_dict())
    json.dump(R,open(f'experiments/e11_{m}.json','w'))
