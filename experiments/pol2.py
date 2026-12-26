"""Policies on the measured San Francisco system. Everything selected on 2022, tested on 2023. usage: pol2.py opt|tune|test"""
from val2 import *
from multiprocessing import Pool
import json,itertools
NS=.45; T21,T22=get(2021),get(2022); TR=[T21,T22]
_c={}
def sim(y):
    if y not in _c: _c[y]=Sim(get(y),TR)
    return _c[y]
def cov_cost(s,N=8): return np.ascontiguousarray((D[:B,K0:].argsort(0,kind='stable').argsort(0)>=N).astype(float)*10)   # coverage objective: 0 if the station is among the N nearest, 10 otherwise
K0=B+H
def score(y,seeds,post=None,cov=False,places=None,**k):
    s=sim(y); S=s.S; out=[]; C0=s.C
    if cov: s.C=cov_cost(s)
    for e in seeds:
        kw=dict(k)
        if places=='bau': sp,p0=bau(S,e); kw.update(post=p0,spost=sp)
        else: kw.update(post=assign(S,post))
        r=s.run(seed=e,noise=NS,**kw); q=summ(r['x'],S['urg'][r['k']]); q.update(moves=r['moves']/365,drive=r['drive']/365/60); out.append({a:float(b) for a,b in q.items()})
    s.C=C0; return out
def demlist(n=45): s=sim(2022); sh=np.bincount(D[:B,K0:].argmin(0),weights=s.w.sum(0),minlength=B); return listposts(sh/sh.sum(),n)
def _j(a): return float(np.mean([r['mean'] for r in score(2022,(500,),post=a)]))
def search(L,pool,log):
    """best single change of one entry of the nested post list (simulated 2022 mean), until no change helps by 0.002 min"""
    cur=_j(L); L=list(L)
    while True:
        c=[(i,b) for i in range(32) for b in range(B) if b!=L[i]]; v=pool.map(_j,[L[:i]+[b]+L[i+1:] for i,b in c],chunksize=24); k=int(np.argmin(v)); print('  ',round(cur,4),'->',round(v[k],4),c[k],file=log,flush=True)
        if v[k]>cur-.002: return L,cur
        # accept several non-conflicting changes at once if they help together
        o=np.argsort(v)[:40]; used=set(); M=list(L)
        for q in o:
            i,b=c[q]
            if v[q]<cur-.002 and i not in used and len(used)<4: M[i]=b; used.add(i)
        w=_j(M); L2=L[:]; L2[c[k][0]]=c[k][1]
        if w<v[k]: L,cur=M,w
        else: L,cur=L2,v[k]
G=[dict(mode=2,alpha=a,theta=th,hor=h,R=2,epoch=e) for a in (.25,.5,.75,1.) for th in (.02,.1,.3) for h in (60.,120.,240.) for e in (30.,60.)]
def _g(a): g,L,cov=a; return float(np.mean([r['mean'] for r in score(2022,(500,),post=L,cov=cov,**g)]))
if __name__=='__main__':
    m=sys.argv[1]; P=int(sys.argv[2])
    with Pool(P) as pool:
        if m=='opt':
            with open('experiments/pol2_opt.log','w') as log: L,v=search(demlist(),pool,log); json.dump(dict(L=[int(x) for x in L],v=v),open('experiments/pol2_list.json','w')); print(v,L[:32])
        if m=='tune':
            L=json.load(open('experiments/pol2_list.json'))['L']; J=[(dict(mode=1,alpha=a,hor=h,th0=t0),L,c) for c in (False,True) for a in (.25,.5,.75,1.) for h in (60.,120.) for t0 in (0.,.1)]+[(g,L,c) for c in (False,True) for g in G]; v=pool.map(_g,J,chunksize=1); json.dump([dict(g=j[0],cov=j[2],v=x) for j,x in zip(J,v)],open('experiments/pol2_tune.json','w'))
            for c in (False,True):
                for md in (1,2): q=sorted([(x,j[0]) for j,x in zip(J,v) if j[2]==c and j[0]['mode']==md],key=lambda z:z[0]); print('coverage' if c else 'response',md,q[0],q[1][0],q[-1][0])
