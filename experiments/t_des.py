import sys,pickle,time; sys.path[:0]=['experiments','src']
from des import *
def go(a):
    c,seed,arm=a; S=pickle.load(open(f'experiments/{c}.pkl','rb')); rng=np.random.default_rng(1000+seed); dd,sv=draw(S,rng,len(S['times'])); T=S['T0']*S['scale_test']; f=5.37 if c=='sf' else 4.15
    pol,SS={'static':(None,None),'pub':(make_policy(S),S['SS']),'cal':(make_policy(S,tau=S['SS']),S['SS']*f),'calpr':(make_policy(S,tau=S['SS']*f),S['SS']*f)}[arm]
    t=time.time(); r,tr,ut,q=simulate(S['times'],S['zones'],dd,sv,S['bases'],T,None if SS is None else SS.tolist(),pol); return c,seed,arm,r.mean(),np.percentile(r,90),(r<=8).mean(),(r<=12).mean(),tr/S['fleet']/365,ut,q,time.time()-t
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as p: R=p.map(go,[(c,s,a) for c in ('sf','si') for s in range(4) for a in ('static','pub','cal','calpr')],chunksize=1)
    d=pd.DataFrame(R,columns='c seed arm mean p90 le8 le12 reloc util queued sec'.split()); print(d.groupby(['c','arm']).mean().round(4).to_string())
