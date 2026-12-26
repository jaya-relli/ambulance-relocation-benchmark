"""Real-data check: trips whose origin is known (unit cleared at a scene, sent again within 2 min) from years not used for the speed model. Estimate the origins from travel times only and compare."""
from recover import *
from ro4 import clean
if __name__=='__main__':
    c=pd.concat([clean(jobs(y)) for y in (2019,2020,2023)]); c=c[c.trav.between(.5,60)]; z=c.z.to_numpy(int); u=c.p3.to_numpy(); x=np.log(c.trav.to_numpy()); pz=c.pz.to_numpy(int); T0=c['T'].to_numpy(); mu0=np.log(np.where(u,A_U+B_U*T0,A_N+B_N*T0)); res=x-mu0
    print('trips',len(c),'residual log: median',np.median(res).round(3),'mean',res.mean().round(3),'sd',res.std().round(3),'robust sd',(np.subtract(*np.percentile(res,[75,25]))/1.349).round(3)); true=np.bincount(D[:B,K:].argmin(0)[pz],minlength=B)/len(pz); dm=np.bincount(D[:B,K:].argmin(0)[z],minlength=B)/len(z)
    best=None
    for k in (0.,.1,.2,.4,.8):
        for sd in (.45,.54,.65):
            p,l=fit(z,u,x,k,sd,60); best=max(best or (-9,),(l,k,sd,tuple(p)))
    p=np.array(best[3]); q=lump(p); print('selected',best[1:3]); st=pd.read_csv('data/processed/fire_stations.csv').name.str.replace('San Francisco Fire Station ','S').tolist()
    for nm,v in (('estimated',q),('calls as proxy',dm)): print(nm,'TV',tv(v,true).round(3),'corr within 4 min',np.corrcoef(smooth(v),smooth(true))[0,1].round(3))
    print('top true',[(st[i],true[i].round(3)) for i in np.argsort(-true)[:8]]); print('top est',[(st[i],q[i].round(3)) for i in np.argsort(-q)[:8]]); cen=lambda v:(v@D[:B,K:]@(np.bincount(z,minlength=TB.shape[1])/len(z))); print('mean free-flow distance to calls: true',cen(true).round(2),'estimated',cen(q).round(2),'calls',cen(dm).round(2)); i=st.index('S51'); print('S51 true/est',true[i].round(3),q[i].round(3))
    # same measure for idle units
    I=np.load('experiments/inv.npz')['p']; print('idle units (2021-22 estimate): distance',cen(lump(I)).round(2),'uniform over stations',cen(np.ones(B)/B).round(2))
