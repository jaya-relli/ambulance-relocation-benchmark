"""Clean speed calibration: unit cleared at a scene (no transport) and redispatched within 2 minutes -> origin and destination known. Then hospitals by EM using the transport time and the next trip."""
from ro3 import *
def clean(d):
    c=d[(d.z>=0)&(d.pz>=0)&d.trav.between(.3,60)&d.gap.between(-1,2)&(~d.ph)&(d.groupby('unit_id').on_scene_dttm.shift().notna())].copy(); c['T']=D[B+H+c.pz.astype(int),B+H+c.z.astype(int)]; c['p3']=c.priority.isin(['3','E','1']); return c
if __name__=='__main__':
    d=pd.concat([jobs(y) for y in (2021,2022)]); c=clean(d); print('clean trips',len(c),c.p3.mean().round(2))
    for p,g in c.groupby('p3'):
        g=g[g['T']>.2]; X=np.c_[np.ones(len(g)),g['T']]; b,*_=np.linalg.lstsq(X,g.trav,rcond=None)
        # median regression by IRLS
        w=np.ones(len(g))
        for _ in range(60): bb=np.linalg.lstsq(X*w[:,None]**.5,g.trav*w**.5,rcond=None)[0]; w=1/np.maximum(abs(g.trav-X@bb).to_numpy(),.05)
        r=np.log(g.trav/(X@bb)); print('urgent' if p else 'normal',len(g),'mean fit',b.round(2),'median fit',bb.round(2),'log-resid sd',r.std().round(2),'spearman',round(g[['T','trav']].corr('spearman').iloc[0,1],2)); print('   ratio by hour block',(g.trav/(X@bb)).groupby(g.hr//4).median().round(2).tolist())
    t=d[(d.z>=0)&d.tran.between(1,60)].copy(); T=D[B+H:,B:B+H][t.z.to_numpy(int)]; nx=d.groupby('unit_id').agg({}) if False else None
    d=d.sort_values(['unit_id','dispatch_dttm']); g=d.groupby('unit_id'); t['nz']=g.z.shift(-1).reindex(t.index) if d.index.is_unique else np.nan
    x=np.log(t.tran.to_numpy())
    for add,sg in ((0.,.3),(2.,.3),(4.,.3)):
        mu=np.log(1.8); p=np.ones(H)/H
        for it in range(150):
            L=np.log(T*np.exp(mu)+add+.3); w=np.log(p+1e-12)-.5*((x[:,None]-L)/sg)**2; w=np.exp(w-w.max(1,keepdims=True)); w/=w.sum(1,keepdims=True); p=w.mean(0); mu+=.5*(w*(x[:,None]-L)).sum()/w.sum()
        ll=np.log((np.exp(-.5*((x[:,None]-np.log(T*np.exp(mu)+add+.3))/sg)**2)/sg*p).sum(1)+1e-12).mean(); print('add',add,'factor',np.exp(mu).round(2),'ll',ll.round(4),dict(zip(HN,p.round(2))))
