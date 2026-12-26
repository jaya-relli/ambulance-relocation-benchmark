import sys,pickle,json,numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore'); sys.path[:0]=['experiments','src']
import geopandas as gpd
from des import *
def dem168(df,zone_ids):
    L=df.set_index(['zone_id','hour_of_week'])['rate_per_occurrence'].to_dict()
    M=np.array([[L.get((z,h),0.) for z in zone_ids] for h in range(168)]); return (np.roll(M,1,0)+M+np.roll(M,-1,0))/3
def incd(T,k):
    I=np.zeros(T.shape)
    for j in range(T.shape[1]): I[np.argsort(T[:,j])[:k],j]=1
    return I
def scale_for(times,zones,S,bases,T,target):
    rng=np.random.default_rng(0); _,sv=draw(S,rng,len(times)); tt=[]
    r,_,_,q=simulate(times,zones,np.zeros(len(times)),sv,bases,T,None); return target/np.median(r)
def sf():
    P='data/processed/'
    st=pd.read_csv(P+'fire_stations.csv'); st['code']=st['name'].str.extract(r'(\d+)$')[0].astype(int).map('{:02d}'.format)
    z=gpd.GeoDataFrame.from_features(json.load(open(P+'zones.geojson'))['features'],crs='EPSG:4326'); zid=list(z.zone_id); T=pd.read_csv(P+'station_zone_traveltime_min.csv',index_col=0).to_numpy(); SS=pd.read_csv(P+'station_station_traveltime_min.csv',index_col=0).to_numpy()
    d=pd.concat([pd.read_parquet(f'data/raw/sf_{y}.parquet') for y in range(2019,2024)],ignore_index=True); m=d[d.unit_type=='MEDIC'].copy(); n_all=len(d)
    yr=m.received_dttm.dt.year; drv=(m.on_scene_dttm-m.response_dttm).dt.total_seconds()/60; ok=(drv>0)&(drv<360)
    drv_med={'test':float(drv[ok&(yr==2023)].median()),'train':float(drv[ok&(yr<2023)].median()),'y2022':float(drv[ok&(yr==2022)].median())}
    # concurrency evidence for fleet size
    m22=m[yr==2022]; daily=m22.groupby(m22.received_dttm.dt.date).unit_id.nunique()
    act=m22.dropna(subset=['dispatch_dttm','available_dttm']); conc=[]
    for win in (4,8,12): conc.append((win,float(act.groupby(act.dispatch_dttm.dt.floor(f'{win}h')).unit_id.nunique().median())))
    m=m.sort_values('dispatch_dttm').drop_duplicates('call_number',keep='first'); yr=m.received_dttm.dt.year
    tr=m[yr<2023]; mt=tr[tr.received_dttm.dt.year==2022]; fs=int(round(mt.groupby(mt.received_dttm.dt.date).unit_id.nunique().median()))
    sh=tr.station_area.value_counts().reindex(st.code).fillna(0).to_numpy(float); sh=sh/sh.sum()
    sh23=m[yr==2023].station_area.value_counts().reindex(st.code).fillna(0).to_numpy(float); sh23=sh23/sh23.sum()
    idx={a:i for i,a in enumerate(zid)}
    def calls(y):
        t=m[yr==y].dropna(subset=['lon','lat','received_dttm','on_scene_dttm']); g=gpd.GeoDataFrame(t[['received_dttm','on_scene_dttm','response_dttm','neighborhoods_analysis_boundaries']],geometry=gpd.points_from_xy(t.lon.astype(float),t.lat.astype(float)),crs='EPSG:4326')
        g=gpd.sjoin(g,z[['zone_id','geometry']],how='inner',predicate='within'); rr=(g.on_scene_dttm-g.received_dttm).dt.total_seconds()/60; g=g[(rr>0)&(rr<120)]; rr=rr[(rr>0)&(rr<120)]
        t0=g.received_dttm.min(); return dict(times=((g.received_dttm-t0).dt.total_seconds()/60).to_numpy(),zones=g.zone_id.map(idx).to_numpy(),real=rr.to_numpy(),grp=g.neighborhoods_analysis_boundaries.fillna('NA').astype(str).to_numpy(),t0=t0)
    f=fit_params(P+'service_time_fits.csv'); S=dict(svc=[f['on_scene_min'],f['transport_min'],f['turnaround_min']],delay=fit_params(P+'dispatch_delay_fit.csv')['dispatch_delay_min'])
    C=calls(2023); C22=calls(2022); b=fleet(sh,fs)
    S.update(name='sf',C22=dict(C22,h0=C22['t0'].dayofweek*24+C22['t0'].hour,m0=C22['t0'].minute+C22['t0'].second/60),T0=T,SS=SS,share=sh,share_test=sh23,fleet=fs,bases=b,**C,h0=C['t0'].dayofweek*24+C['t0'].hour,m0=C['t0'].minute+C['t0'].second/60,demand168=dem168(pd.read_csv(P+'demand_rates.csv'),zid),
      inc=incd(T,8),scale_test=scale_for(C['times'],C['zones'],S,b,T,drv_med['test']),scale=scale_for(C22['times'],C22['zones'],S,b,T,drv_med['train']),drv=drv_med,daily=daily.describe().to_dict(),dq=daily.quantile([.05,.1,.9,.95]).tolist(),conc=conc,n_all=n_all,min_group=30)
    return S
def si():
    P='data/processed/staten_island_'; import phase5_common as p5
    z=pd.read_csv(P+'zones.csv'); zid=list(z.zone_id); T=pd.read_csv(P+'station_zone_traveltime_min.csv',index_col=0).to_numpy(); SS=pd.read_csv(P+'station_station_traveltime_min.csv',index_col=0).to_numpy()
    ff=pd.read_csv(P+'service_time_fits.csv'); f=fit_params(P+'service_time_fits.csv'); c=pd.read_parquet('data/raw/nyc_staten_island_ems_2019_2023.parquet').dropna(subset=['zipcode','incident_datetime','first_activation_datetime','first_on_scene_datetime'])
    c['z']=c.zipcode.astype(str).map(dict(zip(z.zip.astype(str),range(len(z))))); c=c.dropna(subset=['z']); c['z']=c.z.astype(int); near=T.argmin(0)
    n=len(c)/5; fs,ms=p5.estimate_fleet_size(ff,n); yr=c.incident_datetime.dt.year; sh=np.bincount(near[c.z[yr<2023]],minlength=len(T)).astype(float); sh=sh/sh.sum()
    drv=(c.first_on_scene_datetime-c.first_activation_datetime).dt.total_seconds()/60; ok=(drv>0)&(drv<360)
    S=dict(svc=[f['on_scene_min'],f['transport_min'],f['turnaround_min']],delay=f['dispatch_delay_min']); b=fleet(sh,fs)
    def calls(y):
        t=c[yr==y]; t0=t.incident_datetime.min(); return dict(times=((t.incident_datetime-t0).dt.total_seconds()/60).to_numpy(),zones=t.z.to_numpy(),real=((t.first_on_scene_datetime-t.incident_datetime).dt.total_seconds()/60).to_numpy(),grp=t.z.astype(str).to_numpy(),t0=t0)
    C=calls(2023);C22=calls(2022); med=float(ff[ff.interval=='travel_min_reference'].median_min.iloc[0])
    S.update(name='si',C22=dict(C22,h0=C22['t0'].dayofweek*24+C22['t0'].hour,m0=C22['t0'].minute+C22['t0'].second/60),T0=T,SS=SS,share=sh,share_test=sh,fleet=fs,bases=b,**C,h0=C['t0'].dayofweek*24+C['t0'].hour,m0=C['t0'].minute+C['t0'].second/60,demand168=dem168(pd.read_csv(P+'demand_rates.csv'),zid),inc=incd(T,5),scale_test=4.15,
      scale=scale_for(C22['times'],C22['zones'],S,b,T,med),drv=dict(ref=med,test=float(drv[ok&(yr==2023)].median()),train=float(drv[ok&(yr<2023)].median())),mean_service=float(ms),calls_per_year=n,min_group=30)
    return S
if __name__=='__main__':
    for fn in (sf,si):
        S=fn(); pickle.dump(S,open(f'experiments/{S["name"]}.pkl','wb'))
        r=S['real']; r=r[(r>0)&(r<120)]
        print(S['name'],dict(calls=len(S['times']),fleet=S['fleet'],stations=len(set(S['bases'])),scale_test=S['scale_test'],scale_train=S['scale'],drv=S['drv'],real_mean=r.mean(),real_p90=np.percentile(r,90)),{k:S.get(k) for k in ('daily','dq','conc','n_all','mean_service','calls_per_year')})
