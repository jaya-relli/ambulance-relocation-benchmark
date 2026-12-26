"""E6r: policies retuned on 2022 for each improved fixed deployment, then tested on 2023. Also repeats the coverage-model deployment with the 2022 busy fraction."""
from e6b import *
if __name__=='__main__':
    P=int(sys.argv[1]); c='sf'
    G=[dict(mode=m,K=K,mu=mu,rho=rho) for m in ('full','none','soon') for K in (3,5) for mu in (1e-4,1e-3,3e-3,1e-2,3e-2) for rho in (.05,.2)]
    D={'S4':dict(sw=4),'M4':dict(dep='M4'),'Mall':dict(dep='Mall')}; J=[dict(c=c,year=2022,seed=500,D=k,arms={**({'static':D[k]}),**{str(i):dict(G[i],**D[k]) for i in range(j,j+6)}}) for k in D for j in range(0,60,6)]
    R=job(J,'retune_sf',P); B={}
    for k in D:
        E=[(eff(r,i),G[int(i)]) for r in R if r['D']==k for i in r['arms'] if i!='static']
        for nm,f in (('full3',lambda g:g['mode']=='full' and g['K']==3),('full5',lambda g:g['mode']=='full' and g['K']==5),('aware',lambda g:g['mode']=='none'),('oracle',lambda g:g['mode']=='soon')): B[k,nm]=max((e for e in E if f(e[1])),key=lambda e:(round(e[0],6),e[1]['mu']))
    print({str(k):v for k,v in B.items()},flush=True); arms={'static':{}}; ref={}
    for k in D:
        arms[k]=D[k]
        for nm in ('full3','full5','aware','oracle'): arms[k+'+'+nm]=dict(B[k,nm][1],**D[k]); ref[k+'+'+nm]=k
    R=job([dict(c=c,seed=s,arms=arms) for s in range(5)],'retest_sf',P); table(R,arms,ref)
