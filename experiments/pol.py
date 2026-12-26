"""Relocation policies whose model can see which units are busy. c0 modes: full (busy unit = full coverage at its station),
none (busy unit = no coverage), soon (only units that become free within 60 min count; uses true finish times, i.e. optimistic information)."""
import sys; sys.path[:0]=['experiments','src']
from des import *
import lib
from types import SimpleNamespace as NS
_c={}
def L(c):
    if c not in _c: _c[c]=pickle.load(open(f'experiments/{c}.pkl','rb'))
    return _c[c]
def fast_ls(cur0,cost,inc,d,c0,cum,K,R):
    """exact steepest search from stay-put; units at one station are interchangeable. returns assignment"""
    a=cur0.copy(); A=len(a); c=c0+inc[a].sum(0); nm=0
    while True:
        k=np.minimum(c,K).astype(int); best=(1e-9,-1,-1)
        # one representative per (current position, home) pair
        seen=set()
        for i in range(A):
            key=(a[i],cur0[i])
            if key in seen: continue
            seen.add(key); c1=c-inc[a[i]]; k1=np.minimum(c1,K).astype(int); k2=np.minimum(c1+1,K).astype(int)
            loss=d@(cum[k]-cum[k1]); v=inc@(d*(cum[k2]-cum[k1]))-loss-cost[i]+cost[i,a[i]]
            if nm-(a[i]!=cur0[i])>=R:
                kp=v[cur0[i]]; v=np.full(len(v),-np.inf)
                if a[i]!=cur0[i]: v[cur0[i]]=kp
            v[a[i]]=-np.inf; b=int(np.argmax(v))
            if v[b]>best[0]: best=(v[b],i,b)
        if best[1]<0: return a
        _,i,b=best; nm+=int(b!=cur0[i])-int(a[i]!=cur0[i]); c=c-inc[a[i]]+inc[b]; a[i]=b
def policy(S,mu,rho,K=3,mode='full',tau=None,demand=None):
    dem=S['demand168'] if demand is None else demand; z=dem.max(0)>0; dem=dem[:,z]; inc=S['inc'][:,z].astype(float); B=len(inc)
    def pol(idle,t,asg,rem=None):
        if len(idle)<2: return {}
        h=S['h0']+int((S['m0']+t)//60); d=dem[h%168]; us=list(idle); cur=np.array([idle[u] for u in us]); nb=np.zeros(B)
        if mode!='none':
            for u,b in enumerate(asg):
                if u not in idle and (mode=='full' or rem.get(u,1e9)<=60): nb[b]+=1
        c0=nb@inc; q=1-len(idle)/len(asg); w=(1-q)*q**np.arange(K); cum=np.r_[0,np.cumsum(w)]
        a=fast_ls(cur,mu*tau[cur],inc,d,c0,cum,K,max(1,int(round(rho*len(us)))))
        return {u:int(b) for u,b in zip(us,a)}
    pol.needs_rem=mode=='soon'
    return pol
