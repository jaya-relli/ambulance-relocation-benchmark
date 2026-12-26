"""Where the improvement comes from (2023, 5 seeds): random or regular allocation, and log-based or demand-based places. Paired by seed."""
from pol2 import *
if __name__=='__main__':
    d=demlist(); s=sim(2022); sh=np.bincount(D[:B,K0:].argmin(0),weights=s.w.sum(0),minlength=B); sh/=sh.sum(); q=PS/PS.sum(); Lo=json.load(open('experiments/pol2_list.json'))['L']; S=get(2023); se=range(1000,1005); A={}
    def rnd(p,e): r=np.random.default_rng(900+e); return dict(spost=r.choice(B,len(S['tc']),p=p),post=r.choice(B,len(S['da']),p=p))
    Z=sim(2023)
    def go(kw): r=Z.run(noise=NS,**kw); return summ(r['x'],S['urg'][r['k']])
    for nm,f in (('log places, random, choice from logs',lambda e:dict(kappa=kap,**rnd(q,e))),('log places, random',lambda e:rnd(q,e)),('log places, regular',lambda e:dict(post=assign(S,listposts(q,45)))),('demand places, random',lambda e:rnd(sh,e)),('demand places, random, choice from logs',lambda e:dict(kappa=kap,**rnd(sh,e))),('demand places, regular',lambda e:dict(post=assign(S,d))),('optimized places, regular',lambda e:dict(post=assign(S,Lo)))):
        R=[go(dict(seed=e,**f(e))) for e in se]; A[nm]={k:float(np.mean([r[k] for r in R])) for k in R[0]}; print(f'{nm:38s}',{k:round(v,2) for k,v in A[nm].items()},flush=True)
    json.dump(A,open('experiments/decomp.json','w'))
