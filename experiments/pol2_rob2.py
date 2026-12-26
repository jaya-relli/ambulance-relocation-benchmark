"""Further robustness of the policy comparison (2023, 2 seeds): imprecise dispatch, fewer duty periods, slower short trips, and the logic checks of the relocation modes. usage: pol2_rob2.py check|run PROCS"""
import sys; import sys2 as M; import pol2 as Q; from pol2_test import *
from pol2 import *
KEEP=['posts by demand','optimized posts','freed units, response-time','hourly moves, response-time','hourly moves, coverage','hourly moves from demand posts']
def fleet(S,f,seed=5): r=np.random.default_rng(seed); k=r.random(len(S['da']))<f; T=dict(S); T['da']=np.ascontiguousarray(S['da'][k]); T['db']=np.ascontiguousarray(S['db'][k]); return T
V=['choice .4','fleet .9','fleet .8','short trips','noise .54']
_D0=M.DD.copy(); _F=_D0.copy(); _F[:,K0:]=np.maximum(_F[:,K0:],2.3)
def job(a):
    v,n,e=a; k=dict(SEL[n]); S=get(2023); M.DD=_F if v=='short trips' else _D0; M.D[:]=M.DD
    if v.startswith('fleet'): S=fleet(S,float(v.split()[1]))
    if v=='choice .4': k['kappa']=.4
    Q.NS=.54 if v=='noise .54' else .45
    Q._c={2022:Q._c.get(2022) or Sim(T22,TR)}; Q._c[2023]=Sim(S,TR); r=Q.score(2023,(e,),**k)[0]; return v,n,e,r
if __name__=='__main__':
    if sys.argv[1]=='check':
        Z=Q.sim(2023); S=Z.S; L=SEL['optimized posts']['post']; po=assign(S,L); a=Z.run(po,seed=1,noise=NS); b=Z.run(po,seed=1,noise=NS,mode=2,theta=1e9,th0=1e9,epoch=60.); print('never move = fixed posts:',np.array_equal(a['x'],b['x']),'moves',b['moves'],'unserved',b['left'])
        # brute-force value of a move with the audited expected-cost function
        import ctypes as ct; lib=M.lib; lib.ecost.restype=ct.c_double; r=np.random.default_rng(0); mx=0; h=40; SS=np.where(np.eye(B)>0,0,2+B_N*M.D[:B,:B])
        def E(c,q): return lib.ecost(ct.c_int(B),ct.c_int(NZ),p_(ORD),p_(Z.C),p_(Z.W[h].copy()),p_(q),ct.c_double(60.),p_(c))
        for _ in range(40):
            c=np.bincount(r.integers(0,B,12),minlength=B).astype(np.int32); q=np.full(B,.5); v=np.zeros((B,B)); w=Z.W[h].copy(); lib.singles(ct.c_int(B),ct.c_int(NZ),p_(ORD),p_(Z.C),p_(w),p_(q),ct.c_double(60.),p_(c),p_(c.copy()),p_(SS),ct.c_double(60.),ct.c_double(1.),p_(v)); o=int(r.choice(np.flatnonzero(c))); b=int(r.integers(B))
            if o==b: continue
            t=min(1,SS[o,b]/60); c0=c.copy(); c1=c.copy(); c1[o]-=1; c2=c1.copy(); c2[b]+=1; mx=max(mx,abs(v[o,b]-(E(c0,q)-t*E(c1,q)-(1-t)*E(c2,q))))
        print('largest difference of a move value from direct evaluation',mx)
    else:
        J=[(v,n,e) for v in V for n in KEEP for e in (1000,1001)]
        with Pool(int(sys.argv[2])) as pool: R=pool.map(job,J,chunksize=1)
        json.dump(R,open('experiments/pol2_rob2.json','w'))
        for v in V:
            ref=np.array([r[3]['mean'] for r in R if r[0]==v and r[1]=='optimized posts']); print('==',v)
            for n in KEEP: q=[r[3] for r in R if r[0]==v and r[1]==n]; x=np.array([a['mean'] for a in q]); print(f"  {n:38s} mean {x.mean():6.2f} vs optimized {((1-x/ref)*100).mean():+6.2f}%",{k:round(float(np.mean([a[k] for a in q])),2) for k in ('p90','urg','le8u','moves')})
