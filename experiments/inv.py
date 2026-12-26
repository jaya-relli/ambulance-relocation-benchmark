"""Inverse estimation: where do idle units wait, and how strictly is the closest one sent? P(post b | call zone z) ~ p_b exp(-kappa T[b,z]); travel time log-normal around the speed model measured from clean trips. EM + 1-D search. Fitted on 2021-22, tested on 2023."""
import warnings; warnings.filterwarnings('ignore')
from sys2 import *
K=B+H; TB=D[:K,K:]   # candidate places: stations and hospitals
def trips(y,lo=20.):
    d=jobs(y); d=d[(d.z>=0)&d.trav.between(.3,60)&d.gap.between(lo,400)]; return d.z.to_numpy(int),d.priority.isin(['3','E','1']).to_numpy(),np.log(d.trav.to_numpy()),d.hr.to_numpy()
def mu(u): return np.log(np.where(u[:,None],A_U,A_N)+np.where(u[:,None],B_U,B_N)*TB.T[Zc])
def fit(z,u,x,kap,sd,it=60):
    global Zc; Zc=z; M=mu(u); L=np.exp(-.5*((x[:,None]-M)/sd)**2)/sd/np.sqrt(2*np.pi); E=np.exp(-kap*TB); p=np.ones(K)/K
    cz=np.bincount(z,minlength=TB.shape[1])
    for _ in range(it):
        den=p@E; w=L*(p[:,None]*E/den).T[z]; w/=w.sum(1,keepdims=True)+1e-300; n=w.sum(0); p=n/np.maximum(E@(cz/den),1e-12); p/=p.sum()   # MM step of the conditional-logit likelihood
    q=(p[:,None]*E/(p@E)).T; return p,float(np.log((L*q[z]).sum(1)+1e-300).mean())
def ll(p,kap,sd,z,u,x):
    global Zc; Zc=z; L=np.exp(-.5*((x[:,None]-mu(u))/sd)**2)/sd/np.sqrt(2*np.pi); E=np.exp(-kap*TB); return float(np.log((L*(p[:,None]*E/(p@E)).T[z]).sum(1)+1e-300).mean())
if __name__=='__main__':
    a=[trips(y) for y in (2021,2022)]; z,u,x,h=[np.concatenate(v) for v in zip(*a)]; zt,ut,xt,ht=trips(2023); print('trips',len(z),len(zt)); r=np.random.default_rng(0); s=r.choice(len(z),12000,replace=False)
    best=None
    for sd in (.35,.45,.54):
        for k in (0.,.05,.1,.2,.4,.8,1.5):
            p,l=fit(z[s],u[s],x[s],k,sd,40); lt=ll(p,k,sd,zt[:15000],ut[:15000],xt[:15000]); print('sd',sd,'kappa',k,'train',round(l,4),'2023',round(lt,4),'eff. posts',round(1/(p**2).sum(),1))
            if best is None or l>best[0]: best=(l,k,sd)
    dem=np.bincount(z,minlength=TB.shape[1])/len(z); near=np.bincount(D[:B,K:].argmin(0),weights=dem,minlength=K); print('2023 loglik if posts follow demand and closest-type choice:',[ (k,round(ll(near+1e-9,k,.54,zt[:15000],ut[:15000],xt[:15000]),4)) for k in (0.,.4,1.5)])
    l,k,sd=best; p,l=fit(z,u,x,k,sd,80); st=pd.read_csv('data/processed/fire_stations.csv').name.tolist()+HN; o=np.argsort(-p)[:14]; print('best',k,sd,round(l,4),[(st[i],round(p[i],3)) for i in o]); np.savez('experiments/inv.npz',p=p,kappa=k,sd=sd)
