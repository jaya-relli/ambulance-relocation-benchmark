"""Consecutive jobs of the same unit: speed from trips that start at the previous hospital, and what idle time does to travel time."""
import numpy as np,pandas as pd,json
from ro1 import load
Z=np.load('experiments/places.npz'); D,B,H,P=Z['D'],int(Z['B']),int(Z['H']),Z['P']; HN=['ZSFG','UCSF P','UCSF MB','VanNess','MissionB','Davies','StFrancis','StMary','Kaiser','VA','Chinese']
from matplotlib.path import Path
def zones(lon,lat):
    F=json.load(open('data/processed/zones.geojson'))['features']; out=np.full(len(lon),-1); q=np.c_[lon,lat]
    for i,f in enumerate(F):
        g=f['geometry']
        for p in (g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]): out[(out<0)&Path(np.array(p[0])[:,:2]).contains_points(q)]=i
    return out
def jobs(y):
    d=load(y); d['lon']=d.lon.astype(float); d['lat']=d.lat.astype(float); d['z']=zones(d.lon.fillna(0),d.lat.fillna(0)); m=lambda a,b:(d[b]-d[a]).dt.total_seconds()/60
    d['trav']=m('response_dttm','on_scene_dttm'); d['scene']=m('on_scene_dttm','transport_dttm'); d['tran']=m('transport_dttm','hospital_dttm'); d['turn']=m('hospital_dttm','available_dttm'); d['busy']=m('dispatch_dttm','available_dttm'); d['hr']=d.dispatch_dttm.dt.hour
    g=d.groupby('unit_id'); d['gap']=(d.dispatch_dttm-g.end.shift()).dt.total_seconds()/60; d['pz']=g.z.shift(); d['ptran']=g.tran.shift(); d['ph']=g.hospital_dttm.shift().notna(); return d
if __name__=='__main__':
    d=jobs(2022); print('zone found',(d.z>=0).mean().round(3),'arrived',d.trav.notna().mean().round(3),'transported',d.hospital_dttm.notna().mean().round(3),'code',d.priority.value_counts().head(5).to_dict())
    print('durations med/mean',{k:(round(d[k][(d[k]>0)&(d[k]<300)].median(),1),round(d[k][(d[k]>0)&(d[k]<300)].mean(),1)) for k in('trav','scene','tran','turn','busy')})
    print('idle gap before dispatch',d.gap[d.gap.between(-1,300)].quantile([.05,.1,.25,.5,.75,.9]).round(1).tolist(),'share gap<2',(d.gap[d.gap.between(-1,300)]<2).mean().round(3))
    ok=d[(d.z>=0)&d.trav.between(.5,60)&d.gap.between(-1,240)]; print('travel by gap',ok.groupby(pd.cut(ok.gap,[-1,1,3,10,20,40,80,240])).trav.agg(['size','median','mean']).round(2).to_string())
    print('by priority',ok.groupby('priority').trav.agg(['size','median']).head(8).to_string()); print('by hour median',ok.groupby('hr').trav.median().round(1).tolist())
    t=d[(d.z>=0)&d.tran.between(1,60)]; T=D[B+B*0+H+t.z.to_numpy(int)][:,B:B+H] if False else D[B+H:,B:B+H][t.z.to_numpy(int)]
    # hospital mixture: speed factor s_h, log-normal noise, shares p_h (depend on nothing) by EM
    x=np.log(t.tran.to_numpy()); mu=1.; sg=.4; p=np.ones(H)/H; add=1.
    for it in range(80):
        L=np.log(np.maximum(T*np.exp(mu)+add,.3)); w=np.log(p)-.5*((x[:,None]-L)/sg)**2; w=np.exp(w-w.max(1,keepdims=True)); w/=w.sum(1,keepdims=True); p=w.mean(0); r=(w*(x[:,None]-L)).sum()/w.sum(); mu+=r; sg=np.sqrt((w*(x[:,None]-L-r)**2).sum()/w.sum())
    print('transport factor',np.exp(mu).round(2),'sigma',sg.round(2),dict(zip(HN,p.round(3))))
