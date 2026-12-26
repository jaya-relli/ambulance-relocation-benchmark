"""Validation of the log-driven system. Business as usual = waiting places and dispatch choice estimated on 2021-22; tested on 2023."""
from sys2 import *
I=np.load('experiments/inv.npz'); p=I['p']; kap=float(I['kappa']); PS=np.r_[p[:B]]; 
nb_=D[:B,B:B+H].argmin(0); np.add.at(PS,nb_,p[B:])   # hospitals are represented by the closest station
def bau(S,seed): r=np.random.default_rng(900+seed); return r.choice(B,len(S['tc']),p=PS/PS.sum()),r.choice(B,len(S['da']),p=PS/PS.sum())
if __name__=='__main__':
    Tr=[get(2021),get(2022)]
    for y in (2022,2023):
        S=get(y); s=Sim(S,Tr); m=S['meas']; O=summ(S['obs'][m],S['urg'][m]); print(y,'observed',{k:round(float(v),2) for k,v in O.items()}); sh=np.bincount(D[:B,K0:].argmin(0),weights=s.w.sum(0),minlength=B) if (K0:=B+H) else 0; po=assign(S,listposts(sh/sh.sum(),45))
        for nm,kw in (('business as usual',None),('same places, closest unit sent',0.),('posts by demand, same choice',dict(post=po,kappa=kap)),('posts by demand, closest',dict(post=po))):
            if kw is None or kw==0.: sp,p0=bau(S,0); kw=dict(post=p0,spost=sp,kappa=kap if kw is None else 0.)
            r=s.run(noise=.45,**kw); k=r['k']; q=summ(r['x'],S['urg'][k]); print('  ',nm,{a:round(float(v),2) for a,v in q.items()},'wait',round(r['wait'][k].mean(),2))
            if nm=='business as usual':
                ob=pd.DataFrame(dict(o=S['obs'][k],x=r['x'],nb=S['nb'][k],h=((S['h0']+S['rec'][k]//60)%24).astype(int))); g=ob.groupby('nb').agg(o=('o','mean'),x=('x','mean'),n=('o','size')); g=g[g.n>=100]; hh=ob.groupby('h')[['o','x']].mean(); print('     neighbourhoods',len(g),'corr',round(np.corrcoef(g.o,g.x)[0,1],2),'mean abs err %',round((abs(g.x-g.o)/g.o*100).mean(),1),'| hours corr',round(np.corrcoef(hh.o,hh.x)[0,1],2),'mean abs err %',round((abs(hh.x-hh.o)/hh.o*100).mean(),1))
