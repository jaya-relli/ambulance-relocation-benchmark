"""Model-free check: travel time (en route -> on scene) by minutes since the previous job, urgent and other calls, 2021-23."""
from ro3 import *
d=pd.concat([jobs(y) for y in (2021,2022,2023)]); d=d[d.trav.between(.3,60)&d.gap.between(-1,400)]; d['p3']=d.priority.isin(['3','E','1']); d['g']=pd.cut(d.gap,[-1,2,20,60,400],labels=['<2','2-20','20-60','>60'])
print(d.groupby(['p3','g'],observed=True).trav.agg(['size','median','mean']).round(2).to_string()); d['free']=np.nan
for p in (True,False):
    q=d[d.p3==p]; X=q.copy(); m=q.groupby('z').trav.transform('median'); print('urgent' if p else 'other','mean difference to the median of the same zone',(q.trav-m).groupby(q.g,observed=True).mean().round(2).to_dict())
