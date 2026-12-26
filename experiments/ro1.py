"""Rosters from dispatch logs (San Francisco): a unit is on duty from its first to its last activity of a work period; work periods are separated by GAP hours without activity."""
import pandas as pd,numpy as np
def load(y,types=('MEDIC',)):
    d=pd.read_parquet(f'data/raw/sf_{y}.parquet'); d=d[d.unit_type.isin(types)].dropna(subset=['dispatch_dttm']).copy()
    e=d[['available_dttm','hospital_dttm','on_scene_dttm','dispatch_dttm']].max(axis=1); d['end']=e.where((e-d.dispatch_dttm)<pd.Timedelta('6h'),d.dispatch_dttm+pd.Timedelta('1h')); return d.sort_values(['unit_id','dispatch_dttm'])
def shifts(d,gap=5.):
    prev=d.groupby('unit_id').end.cummax().groupby(d.unit_id).shift(); new=((d.dispatch_dttm-prev)>pd.Timedelta(hours=gap))|prev.isna(); k=new.cumsum()
    return d.groupby(k).agg(unit=('unit_id','first'),a=('dispatch_dttm','min'),b=('end','max'),n=('unit_id','size'))
def onduty(s,y):
    h=pd.date_range(f'{y}-01-01',f'{y+1}-01-01',freq='30min'); return pd.Series(np.searchsorted(np.sort(s.a.values),h.values,'right')-np.searchsorted(np.sort(s.b.values),h.values,'right'),h)
if __name__=='__main__':
    for y in (2022,2023):
        d=load(y); print(y,'assignments',len(d),'units',d.unit_id.nunique(),'per day',d.groupby(d.dispatch_dttm.dt.date).unit_id.nunique().median())
        for g in (3,5,7):
            s=shifts(d,g); L=(s.b-s.a).dt.total_seconds()/3600; c=onduty(s,y); print(' gap',g,'shifts',len(s),'length quantiles',L.quantile([.1,.25,.5,.75,.9]).round(1).tolist(),'calls/shift',round(s.n.mean(),1),'on duty mean',round(c.mean(),1),'q5-95',c.quantile([.05,.5,.95]).tolist())
        s=shifts(d,5); c=onduty(s,y); print(' on duty by hour',c.groupby(c.index.hour).mean().round(0).astype(int).tolist()); print(' shift starts by hour',s.a.dt.hour.value_counts().sort_index().tolist())
        busy=(d.end-d.dispatch_dttm).dt.total_seconds().sum()/3600; print(' busy hours',round(busy),'util of on-duty',round(busy/(c.mean()*8760),2)); u=d.unit_id.value_counts(); print(' ids',u.head(60).to_dict())
        for a,b in (('received_dttm','entry_dttm'),('entry_dttm','dispatch_dttm'),('dispatch_dttm','response_dttm'),('response_dttm','on_scene_dttm'),('received_dttm','on_scene_dttm')): x=(d[b]-d[a]).dt.total_seconds()/60; x=x[(x>=0)&(x<240)]; print('  ',a[:-5],'->',b[:-5],x.quantile([.1,.5,.9]).round(1).tolist(),'mean',round(x.mean(),2))
