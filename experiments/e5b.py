"""E5b: operational epochs with the availability-aware model and the original one; move limits rho; presolved QUBO size; exact MILP vs steepest search; full QUBO runs."""
from e6b import *
from dmexclp_qubo import slack_bit_weights
import dimod
from dwave.samplers import SimulatedAnnealingSampler,TabuSampler
nb_=lambda U:len(slack_bit_weights(int(U)))
def collect(c,kw,ne,n=None):
    S=L(c); f=S['scale']; n=n or len(S['times']); rng=np.random.default_rng(5); dd,sv=draw(S,rng,n); SS=S['SS']*f; st=[]; pl=policy(S,tau=SS,**kw); z=S['demand168'].max(0)>0; dem=S['demand168'][:,z]; inc=S['inc'][:,z].astype(float); B=len(inc); K=kw['K']
    def rec(idle,t,asg,rem=None):
        if len(idle)>1:
            us=list(idle); cur=np.array([idle[u] for u in us]); nb=np.zeros(B)
            if kw['mode']!='none':
                for u,b in enumerate(asg):
                    if u not in idle and (kw['mode']=='full' or rem.get(u,1e9)<=60): nb[b]+=1
            h=S['h0']+int((S['m0']+t)//60); q=1-len(us)/len(asg); st.append((cur,nb@inc,q,dem[h%168],SS[cur]))
        return pl(idle,t,asg,rem) if kw['mode']=='soon' else pl(idle,t,asg)
    rec.needs_rem=kw['mode']=='soon'; simulate(S['times'][:n],S['zones'][:n],dd,sv,S['bases'],S['T0']*f,SS.tolist(),rec); i=np.sort(np.random.default_rng(0).choice(len(st),ne,replace=False)); return [st[k] for k in i],inc,len(S['demand168'][0])
def prob(s,inc,kw,rho):
    cur,c0,q,d,tau=s; K=kw['K']; k=(d>0)&(c0<K); return lib.Prob(NS(n_ambulances=len(cur),n_bases=len(inc),n_zones=int(k.sum()),K=K,tau=tau,demand=d[k],cur_base=cur,q=q,mu=kw['mu'],R_max=max(1,int(round(rho*len(cur)))),weights=(1-q)*q**np.arange(K),coverage_sets=None),c0[k],inc[:,k]),float(d.sum()*((1-q)*q**np.arange(K)).sum())
def work(a):
    c,nm,kw,rho,s,inc,J=a
    if not ((s[3]>0)&(s[1]<kw['K'])).any(): # every zone with demand is saturated: staying is optimal, nothing to solve
        A,B,K=len(s[0]),len(inc),kw['K']; R=max(1,int(round(rho*A))); return dict(c=c,model=nm,rho=rho,A=A,R=R,zones=0,full=A*B+J*K+J*(K-1)+J*nb_(A)+nb_(R),red=0,gain=0.,moves=0,ls_gap=0.,greedy=None,t_milp=0.,t_ls=0.,PR=None,PC=None,P0=0.,m=None,triv=1)
    p,cm=prob(s,inc,kw,rho); f0=p.f(p.cur); t=time.perf_counter(); fo=lib.agg_milp(p,60)[0]; t1=time.perf_counter()-t; t=time.perf_counter(); x=fast_ls(p.cur,p.cost,p.inc,p.d,p.c0,p.cum,p.K,p.R); t2=time.perf_counter()-t; g=lib.greedy(p); A,B,K=p.A,p.B,p.K
    full=A*B+J*K+J*(K-1)+J*nb_(A)+nb_(p.R); red=A*B+int((K-p.c0).sum())+sum(nb_(A) for _ in range(p.J))+nb_(p.R)
    m=float(max((p.d[:,None]*p.inst.weights[None]).max(),p.cost.max())); PR=cm+p.cost.sum()+1; P0=p.d.sum()*p.inst.weights.sum()-f0
    return dict(c=c,model=nm,rho=rho,A=A,R=p.R,zones=p.J,full=full,red=red,gain=(fo-f0)/cm*100,moves=int((x!=p.cur).sum()),ls_gap=(fo-p.f(x))/cm*100,greedy=(p.f(g)-f0)/cm*100 if p.feas(g) else None,t_milp=t1*1e3,t_ls=t2*1e3,PR=PR,PC=cm,P0=P0,m=m,triv=0)
def reduced(p,P):
    """QUBO without order constraints (redundant: weights are non-increasing), without saturated or zero-demand zones; levels already covered by c0 are dropped."""
    A,B,J,K=p.A,p.B,p.J,p.K; lev=[(j,k) for j in range(J) for k in range(int(p.c0[j]),K)]; n=A*B+len(lev); yi={jk:A*B+i for i,jk in enumerate(lev)}; rows=[]; con=[]
    def add(ix,cf,U,c):
        nonlocal n; w=slack_bit_weights(int(U)) if U else []; ix=list(ix)+list(range(n,n+len(w))); cf=list(cf)+[-v for v in w]; n+=len(w); rows.append((ix,cf)); con.append(c)
    for a in range(A): add(range(a*B,a*B+B),[1]*B,0,-1)
    for j in range(J): bs=np.flatnonzero(p.inc[:,j]); ys=[yi[j,k] for k in range(int(p.c0[j]),K)]; add([a*B+b for a in range(A) for b in bs]+ys,[1]*(A*len(bs))+[-1]*len(ys),A,0)
    add([a*B+p.cur[a] for a in range(A)],[1]*A,p.R,-(A-p.R))
    M=np.zeros((len(rows),n))
    for r,(ix,cf) in enumerate(rows): M[r,ix]=cf
    con=np.array(con,float); obj=np.zeros(n); obj[:A*B]=p.cost.ravel()
    for (j,k),i in yi.items(): obj[i]=-p.d[j]*p.inst.weights[k]
    G=M.T@M; return obj+P*(np.diag(G)+2*M.T@con),2*P*np.triu(G,1),n,M,con
def qrun(a):
    c,e,s,inc,kw,rho,sn=a; p,cm=prob(s,inc,kw,rho); f0=p.f(p.cur); fo=lib.agg_milp(p,60)[0]; m=float(max((p.d[:,None]*p.inst.weights[None]).max(),p.cost.max())); P=p.d.sum()*p.inst.weights.sum()-f0+.1*m
    lin,U,n,M,con=reduced(p,P); i,j=np.nonzero(U); bqm=dimod.BQM.from_numpy_vectors(lin,(i,j,U[i,j]),0.,'BINARY'); t=time.perf_counter()
    ss=SimulatedAnnealingSampler().sample(bqm,num_reads=20,num_sweeps=1000,seed=e) if sn=='SA' else TabuSampler().sample(bqm,num_reads=1,timeout=20000,seed=e); dt=time.perf_counter()-t
    o=np.argsort(np.array(list(ss.variables))); best=-np.inf; one=0
    for z in ss.record.sample[:,o]: x=z[:p.A*p.B].reshape(p.A,p.B); one=max(one,(x.sum(1)==1).mean()); best=max(best,p.f(p.repair(x)))
    return dict(c=c,e=e,solver=sn,n=n,coup=len(i),t=dt,onehot=float(one),gain=(fo-f0)/cm*100,rep=(best-f0)/cm*100)
if __name__=='__main__':
    T=[];Q=[]
    for c in ('sf','si'):
        ab=best(c)[0]
        for nm,kw in (('original',ab['full3']),('aware',ab['aware']),('full5',ab['full5']),('oracle',ab['oracle'])):
            st,inc,J=collect(c,kw,60)
            for rho in ((.05,.1,.2,.4,1.) if nm in ('original','aware') else (.05,)): T+=[(c,nm,kw,rho,s,inc,J) for s in st]
            if nm=='aware': cand=[e for e in range(60) if (lambda p:lib.agg_milp(p,60)[0]-p.f(p.cur)>1e-6)(prob(st[e],inc,kw,.2)[0])]; print(c,'epochs where moving helps at rho=.2:',len(cand),flush=True); Q+=[(c,e,st[e],inc,kw,.2,sn) for e in cand[:3] for sn in ('SA','Tabu')]
    with Pool(int(sys.argv[1])) as p: R=p.map(work,T,chunksize=5); d=pd.DataFrame(R); print(d.groupby(['c','model','rho'])[['A','R','zones','full','red','gain','moves','greedy','t_ls','PR','PC','P0','m','triv']].mean().round(3).to_string()); print(d.groupby(['c','model','rho']).agg(ls_exact=('ls_gap',lambda x:(x<1e-6).mean()),ls_max=('ls_gap','max'),t_med=('t_milp','median'),t_max=('t_milp','max'),stay=('gain',lambda x:(x<1e-6).mean()),gmax=('gain','max'),greedy_worse=('greedy',lambda x:(x<-1e-6).mean())).round(4).to_string(),flush=True); G=p.map(qrun,Q,chunksize=1)
    print(pd.DataFrame(G).round(3).to_string()); json.dump(dict(ep=R,qubo=G),open('experiments/e5b.json','w'))
