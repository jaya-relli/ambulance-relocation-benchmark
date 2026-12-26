import warnings; warnings.filterwarnings('ignore')
"""Log-driven San Francisco system: measured rosters, job durations, urgency; policies for freed and idle units. Run from repo/."""
import os,sys,pickle,ctypes as ct,numpy as np,pandas as pd
sys.path[:0]=['experiments']
from ro3 import jobs,D,B,H,P,HN
from ro1 import shifts
A_N,B_N,A_U,B_U=5.08,1.33,1.52,.99; SD=.5
NZ=D.shape[0]-B-H
def hospital(d,rng,add=2.,sg=.3,fac=1.41,mode='em'):
    """place index of the hospital: sampled from its posterior given scene zone and transport time"""
    T=D[B+H:,B:B+H][d.z.to_numpy(int)]
    if mode=='near': return B+T.argmin(1)
    if mode=='zsfg': return np.full(len(d),B)
    x=np.log(d.tran.clip(1,60).fillna(13).to_numpy()); L=np.log(T*fac+add+.3); p=np.ones(H)/H
    for _ in range(60): w=np.log(p+1e-12)-.5*((x[:,None]-L)/sg)**2; w=np.exp(w-w.max(1,keepdims=True)); w/=w.sum(1,keepdims=True); p=w.mean(0)
    return B+(w.cumsum(1)>rng.random(len(d))[:,None]).argmax(1)
def build(y,gap=5.,pad=30.,hosp='em'):
    d=jobs(y); s=shifts(d,gap); t0=pd.Timestamp(f'{y}-01-01'); mn=lambda x:((x-t0).dt.total_seconds()/60).to_numpy(); rng=np.random.default_rng(7)
    d=d[d.z>=0].copy(); arr=d.trav.notna()&(d.trav>=0)&(d.trav<120); d['arr']=arr; d['busy']=(d.end-d.dispatch_dttm).dt.total_seconds()/60; d['ons']=(d.end-d.on_scene_dttm).dt.total_seconds()/60
    first=d[arr].sort_values('on_scene_dttm').drop_duplicates('call_number').index; d['prim']=False; d.loc[first,'prim']=True
    rec=mn(d.received_dttm); ent=np.clip(np.nan_to_num(mn(d.entry_dttm)-rec,nan=1.4),0,10); obs=((d.on_scene_dttm-d.received_dttm).dt.total_seconds()/60).to_numpy(); dis=mn(d.dispatch_dttm)-rec; lag=np.clip(np.nan_to_num(mn(d.response_dttm)-mn(d.dispatch_dttm),nan=.1),0,5); ent=np.clip(np.nan_to_num(dis,nan=2.),0,60)+lag-.6; tc=rec+ent+.6
    ext=~d.prim.to_numpy(); tc=np.where(ext,np.maximum(tc,mn(d.dispatch_dttm)),tc)   # further units: when they were really sent
    svc=np.where(arr,d.ons.clip(1,360).fillna(60),d.busy.clip(.5,360).fillna(8)); trn=d.hospital_dttm.notna().to_numpy()&arr.to_numpy(); rel=(B+H+d.z.to_numpy(int)); rel[trn]=hospital(d[trn],rng,mode=hosp)
    o=np.argsort(tc,kind='stable'); f=lambda a:np.asarray(a)[o]; ok=(obs>0)&(obs<120)&d.prim.to_numpy()
    S=dict(y=y,tc=f(tc),pre=f(ent+.6),z=f(d.z.to_numpy(int)).astype(np.int32),urg=f(d.priority.isin(['3','E','1']).to_numpy()).astype(np.int32),svc=f(svc),rel=f(rel).astype(np.int32),cancel=f((~arr).to_numpy()).astype(np.int32),meas=f(ok),obs=f(obs),nb=f(d.neighborhoods_analysis_boundaries.fillna('NA').astype(str)),rec=f(rec),
      da=mn(s.a)-pad,db=mn(s.b)+pad,h0=t0.dayofweek*24); q=np.argsort(S['da'],kind='stable'); S['da']=np.maximum(S['da'][q],0.); S['db']=S['db'][q]; return S
def get(y,**k):
    f=f'experiments/sys_{y}'+''.join(f'_{a}{b}' for a,b in sorted(k.items()))+'.pkl'
    if not os.path.exists(f): pickle.dump(build(y,**k),open(f,'wb'))
    return pickle.load(open(f,'rb'))
lib=ct.CDLL(os.path.abspath('experiments/sim2.dll'),winmode=0); p_=lambda a:a.ctypes.data_as(ct.c_void_p)
ORD=np.ascontiguousarray(np.argsort(D[:B,B+H:],0,kind='stable').T.astype(np.int32)); DD=np.ascontiguousarray(D)
def demand(Ss):
    w=np.zeros((168,NZ))
    for S in Ss: h=((S['h0']+S['tc']//60)%168).astype(int); np.add.at(w,(h[S['meas']],S['z'][S['meas']]),1)
    n=sum(1 for _ in Ss)*52.14; w=(np.roll(w,1,0)+w+np.roll(w,-1,0))/3; return w/n
class Sim:
    def __init__(s,S,train,ush=None):
        s.S=S; s.w=demand(train); s.lam=np.array([sum(np.bincount(((T['h0']+T['tc']//60)%168).astype(int),minlength=168) for T in train)/(len(train)*52.14)])[0]/60; s.busy=np.mean([(T['svc']+np.where(T['cancel'],0,9.)).mean() for T in train]); s.W=np.ascontiguousarray(s.w/s.w.sum(1,keepdims=True)); s.at=np.ascontiguousarray(s.lam*s.busy); u=np.mean([T['urg'][T['meas']].mean() for T in train]) if ush is None else ush
        s.C=np.ascontiguousarray((u*(A_U+B_U*D[:B,B+H:])+(1-u)*(A_N+B_N*D[:B,B+H:]))*np.exp(SD**2/2))
    def run(s,post,mode=0,seed=0,epoch=60.,alpha=.5,theta=.05,hor=120.,R=1,th0=0.,scale=1.,noise=SD,da=None,db=None,kappa=0.,spost=None):
        S=s.S; m=len(S['tc']); rng=np.random.default_rng(seed); eps=np.exp(noise*rng.standard_normal(m)); r,w,who,st=np.zeros(m),np.zeros(m),np.zeros(m,np.int32),np.zeros(4); da=S['da'] if da is None else da; db=S['db'] if db is None else db; post=np.ascontiguousarray(post,np.int32)
        cfg=np.array([A_N*scale,B_N*scale,A_U*scale,B_U*scale,2.,B_N*scale,mode,epoch,alpha,theta,hor,R,60.,th0,kappa,seed]); sp=None if spost is None else p_(np.ascontiguousarray(spost,np.int32))
        lib.sim2(ct.c_int(D.shape[0]),ct.c_int(B),ct.c_int(NZ),ct.c_int(B+H),p_(DD),ct.c_int(m),p_(S['tc']),p_(S['z']),p_(S['urg']),p_(eps),p_(S['svc']),p_(S['rel']),p_(S['cancel']),ct.c_int(len(da)),p_(da),p_(db),p_(post),p_(cfg),p_(ORD),p_(s.C),p_(s.W),p_(s.at),ct.c_double(S['h0']),p_(r),p_(w),p_(who),p_(st),sp,None)
        k=S['meas']&(who>=0)&(r>0); return dict(x=(S['pre']+w+r)[k],k=k,wait=w,trav=r,moves=st[0],drive=st[1],left=st[2],ev=st[3])
def summ(x,urg,obs=None): return dict(mean=x.mean(),p50=np.median(x),p90=np.percentile(x,90),urg=x[urg==1].mean(),nor=x[urg==0].mean(),urg90=np.percentile(x[urg==1],90),le8u=(x[urg==1]<=8).mean()*100,le10u=(x[urg==1]<=10).mean()*100)
def listposts(share,n):
    """nested list of posts for successive units on duty (highest quotient), cycled over shifts by order of start"""
    c=np.zeros(len(share)); out=[]
    for _ in range(n): b=int(np.argmax(share/(2*c+1))); out.append(b); c[b]+=1
    return out
def assign(S,lst):
    """each starting unit takes the first free entry of the list"""
    import heapq; free=list(range(len(lst))); heapq.heapify(free); act=[]; post=np.zeros(len(S['da']),np.int32)
    for i in range(len(post)):
        while act and act[0][0]<=S['da'][i]: heapq.heappush(free,heapq.heappop(act)[1])
        k=heapq.heappop(free) if free else i%len(lst); post[i]=lst[k]; heapq.heappush(act,(S['db'][i],k))
    return post
