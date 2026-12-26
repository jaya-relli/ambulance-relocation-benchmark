"""Fast re-implementation of des_simulator.DESSimulator semantics with per-call pre-drawn service times,
plus options the original lacks: calibrated relocation travel, exact-MILP / VNS relocation policy."""
import sys,heapq,ast,pickle,os,numpy as np,pandas as pd
sys.path[:0]=['experiments','src']
from scipy import stats
D={'weibull_min':stats.weibull_min,'gamma':stats.gamma,'lognorm':stats.lognorm}
def simulate(times,zones,delay,service,bases,T,SS,policy=None,epoch=60.,ttl=240.):
    """times: received time; delay: dispatch delay; T[base,zone] calibrated travel; SS[base,base] relocation travel. returns response array, trips, busy minutes, max queue"""
    n=len(times); t_call=times+delay; order=np.argsort(t_call,kind='stable'); U=len(bases)
    home=list(bases); asg=list(bases); idle=dict(enumerate(bases)); busy=[]; wait=[]; resp=np.full(n,np.nan); ver=[0]*U; trips=0; busym=0.; queued=0
    Tl=T.tolist(); t_call=t_call.tolist(); zl=zones.tolist(); sv=service.tolist(); tr=times.tolist()
    tmax=t_call[order[-1]]; ev=[]; seq=0
    if policy is not None:
        t=epoch
        while t<=tmax: ev.append((t,1,seq,None)); seq+=1; t+=epoch
        heapq.heapify(ev)
    def disp(c,u,b,t):
        nonlocal busym
        w=Tl[b][zl[c]]; heapq.heappush(busy,(t+w+sv[c],u)); resp[c]=t-tr[c]+w; busym+=w+sv[c]
    def free(t):
        while busy and busy[0][0]<=t:
            ft,u=heapq.heappop(busy)
            if wait: disp(wait.pop(0),u,asg[u],ft)
            else: idle[u]=asg[u]
    def reloc(u,nb,t):
        nonlocal trips,seq
        ob=idle.pop(u); heapq.heappush(busy,(t+SS[ob][nb],u)); asg[u]=nb; trips+=1; ver[u]+=1
        if ttl is not None and nb!=home[u]: heapq.heappush(ev,(t+ttl,2,seq,(u,ver[u]))); seq+=1
    def handle(e):
        t,k,_,pl=e; free(t)
        if k==1:
            for u,nb in (policy(dict(idle),t,asg,{u:ft-t for ft,u in busy}) if getattr(policy,'needs_rem',False) else policy(dict(idle),t,asg)).items():
                if u in idle and nb!=idle[u]: reloc(u,nb,t)
        else:
            u,v=pl
            if ver[u]!=v or asg[u]==home[u]: return
            if u in idle: reloc(u,home[u],t)
            else: asg[u]=home[u]
    for c in order.tolist():
        t=t_call[c]
        while ev and ev[0][0]<t: handle(heapq.heappop(ev))
        free(t)
        if idle:
            z=zl[c]; bu=None; bt=1e18
            for u,b in idle.items():
                w=Tl[b][z]
                if w<bt: bt,bu=w,u
            b=idle.pop(bu); disp(c,bu,b,t)
        else: wait.append(c); queued+=1
    free(1e18)
    return resp,trips,busym/(U*(tmax-t_call[order[0]])),queued
def fit_params(path):
    f=pd.read_csv(path); return {r['interval']:(D[r['best_dist']],ast.literal_eval(r['best_params'])) for _,r in f.iterrows()}
def draw(S,rng,n,scale=1.):
    dd=S['delay'][0].rvs(*S['delay'][1],size=n,random_state=rng)
    sv=sum(d.rvs(*p,size=n,random_state=rng) for d,p in S['svc'])*scale
    return dd,sv
def fleet(share,n):
    raw=share*n; bc=np.floor(raw).astype(int); o=np.argsort(-(raw-bc),kind='stable')[:n-bc.sum()]; bc[o]+=1
    return [i for i,c in enumerate(bc) for _ in range(c)]
def make_policy(S,mu=.2,K=3,rfrac=.2,solver='greedy',demand=None,tau=None,stat=None):
    inc=S['inc']; dem=S['demand168'] if demand is None else demand; tau_ss=np.asarray(S['SS']) if tau is None else tau; B=inc.shape[0]
    import lib
    from types import SimpleNamespace as NS
    def pol(idle,t,asg):
        if len(idle)<2: return {}
        h=S['h0']+int((S['m0']+t)//60); d=dem[h%168]; us=list(idle); cur=np.array([idle[u] for u in us]); nb=np.zeros(B)
        for u,b in enumerate(asg):
            if u not in idle: nb[b]+=1
        c0=nb@inc; q=1-len(idle)/len(asg); w=(1-q)*q**np.arange(K); R=max(1,int(round(rfrac*len(us)))); tau=tau_ss[cur]
        inst=NS(n_ambulances=len(us),n_bases=B,n_zones=inc.shape[1],K=K,tau=tau,demand=d,cur_base=cur,q=q,mu=mu,R_max=R,weights=w,coverage_sets=None)
        p=lib.Prob(inst,c0,inc); a=lib.greedy(p)
        if solver!='greedy':
            fg=p.f(a)
            f,a2=lib.agg_milp(p) if solver=='milp' else lib.ls_vnd(p,a.copy())
            if stat is not None: stat.append((fg,f,p.f(p.cur),d@np.full(len(d),w.sum()),len(us)))
            a=a2 if f>fg+1e-9 else a
        return {u:int(b) for u,b in zip(us,a)}
    return pol
