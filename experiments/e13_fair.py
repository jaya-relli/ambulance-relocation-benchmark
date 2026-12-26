"""E13: the coverage policies get the same choice of return rule as the response-time policy.
usage: e13_fair.py tune|test <city> <procs>. Selection on 2022, test on 2023."""
from e6 import *
def grid(): return [dict(mode=m,K=K,mu=mu,rho=rho,ttl=t) for t in (None,60.) for m in ('full','none','soon') for K in (3,5) for mu in (1e-4,1e-3,3e-3,1e-2,3e-2) for rho in (.05,.2)]
def families(c):
    """best setting per busy rule over all return rules (240 min from e6_tune), 2022"""
    R=json.load(open(f'experiments/e6_tune_{c}.json'))+json.load(open(f'experiments/e6_fair_tune_{c}.json')); out={}
    for r in R:
        g=r['arms']['x']; e=eff(r,'x'); k=g['mode']
        if k not in out or e>out[k][1]+1e-9: out[k]=(g,e)
    return out
if __name__=='__main__':
    m,c,P=sys.argv[1],sys.argv[2],int(sys.argv[3])
    if m=='tune':
        G=grid(); R=job([dict(c=c,year=2022,seed=500,arms={'static':{},'x':g}) for g in G],'fair_tune_'+c,P)
        for g,r in sorted(zip(G,R),key=lambda z:-eff(z[1],'x'))[:12]: print(round(eff(r,'x'),3),round(r['x']['reloc'],4),g)
        print({k:(g,round(e,3)) for k,(g,e) in families(c).items()})
    else:
        F={k:g for k,(g,e) in families(c).items()}; arms={'static':{},**F}
        R=job([dict(c=c,seed=s,arms=arms) for s in range(20)],'fair_test_'+c,P)
        for k in F: 
            e=np.array([eff(r,k) for r in R]); a=lambda f:np.mean([r[k][f] for r in R]); print(k,F[k],round(e.mean(),3),'+-',round(1.96*e.std(ddof=1)/20**.5,3),'mean',round(a('mean'),3),'p90',round(a('p90'),2),'le8',round(100*a('le8'),2),'le12',round(100*a('le12'),2),'ratio',round(a('equity'),2),'moves',round(a('reloc'),4))
