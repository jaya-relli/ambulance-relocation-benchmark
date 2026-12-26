"""check: C kernel against a direct, independent Python evaluation of the same definition"""
from rt import *
S=L('sf'); f=S['scale']; r=RT(S,S['T0']*f,S['SS']*f,H=120.,alpha=.4); rng=np.random.default_rng(3); worst=0
def E(units,q,h):
    t=0
    for j in range(r.J):
        o=sorted(units,key=lambda b:(r.C[b,j],b)); p=1.; e=0.
        for b in o: e+=p*(1-q[b])*r.C[b,j]; p*=q[b]
        t+=r.w[h,j]*(e+p*r.tail)
    return t
def G(idle,full,mv,q,h):
    ev=sorted((min(1,r.SS[o,b]/r.H),o,b) for o,b in mv); tot=0
    for a,un in ((.4,idle),(.6,full)):
        u=list(un); base=E(u,q,h); [u.remove(o) for _,o,_ in ev]; last=0; c=0
        for t,o,b in ev: c+=(t-last)*E(u,q,h); u.append(b); last=t
        tot+=.4*0+a*(base-c-(1-last)*E(u,q,h))
    return tot
for _ in range(25):
    full=rng.integers(0,r.B,38).tolist(); idle=full[:rng.integers(4,30)]; q=1-len(idle)/38; h=int(rng.integers(168)); ic=np.bincount(idle,minlength=r.B).astype(np.int32); fc=np.bincount(full,minlength=r.B).astype(np.int32); lev=r.levels(ic,fc,len(idle),38,h); q=lev[0][2]; v=r.singles(ic,lev,h)
    o1,o2=idle[0],idle[1]; b1,b2=rng.integers(0,r.B,2); 
    if b1==o1 or b2==o2: continue
    worst=max(worst,abs(v[o1,b1]-G(idle,full,[(o1,b1)],q,h)),abs(r.seconds(ic,lev,h,o1,b1)[o2,b2]-G(idle,full,[(o1,b1),(o2,b2)],q,h)))
print('largest difference',worst); import time; t=time.time(); [r.best(ic,fc,len(idle),38,5,2) for _ in range(200)]; print('ms per decision',(time.time()-t)*5)
