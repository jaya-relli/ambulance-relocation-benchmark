import sys,pickle,time; sys.path[:0]=['experiments','src']
from des import *; import lib
for c in ('sf','si'):
    S=pickle.load(open(f'experiments/{c}.pkl','rb')); f=S['scale']; n=6000 if c=='sf' else 5000
    rng=np.random.default_rng(1); dd,sv=draw(S,rng,n)
    for mu in (.037,.01):
        for sol in ('ls','milp'):
            st=[]; t=time.time(); r,tr,_,_=simulate(S['times'][:n],S['zones'][:n],dd,sv,S['bases'],S['T0']*f,(S['SS']*f).tolist(),make_policy(S,mu=mu,tau=S['SS']*f,solver=sol,stat=st)); a=np.array(st)
            cm=a[:,3]; print(c,mu,sol,'epochs',len(st),'ms/epoch',round((time.time()-t)/len(st)*1e3,1),'greedy gap% mean/max',((a[:,1]-a[:,0])/cm*100).mean().round(3),((a[:,1]-a[:,0])/cm*100).max().round(3),'opt-stay gain%',((a[:,1]-a[:,2])/cm*100).mean().round(3),'greedy-stay',((a[:,0]-a[:,2])/cm*100).mean().round(3),'reloc',tr,flush=True)
