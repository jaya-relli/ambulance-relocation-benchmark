"""Can the waiting places be recovered? Synthetic trips with known places p*, same calls and noise as the logs; then refit. Also: year-to-year stability of the estimate and a bootstrap."""
import sys; from inv import *; import inv
def lump(p): q=p[:B].copy(); np.add.at(q,D[:B,B:K].argmin(0),p[B:]); return q
def tv(a,b): return .5*np.abs(a-b).sum()
def smooth(p,T=4.): W=D[:B,:B]<=T; return np.array([p[W[b]].sum() for b in range(B)])   # share within 4 free-flow minutes of each station
if __name__=='__main__':
    m=sys.argv[1]; r=np.random.default_rng(int(sys.argv[2])); a=[trips(y) for y in (2021,2022)]; z,u,x,h=[np.concatenate(v) for v in zip(*a)]; I=np.load('experiments/inv.npz'); ph=I['p']; E=np.exp(-.4*TB)
    dem=np.bincount(D[:B,K:].argmin(0),weights=np.bincount(z,minlength=TB.shape[1])/len(z),minlength=K)
    if m=='syn':
        for nm,ps in (('estimate',ph),('demand',dem),('uniform',np.ones(K)/K)):
            s=r.choice(len(z),25000,replace=False); Q=(ps[:,None]*E/(ps@E)).T[z[s]]; b=(Q.cumsum(1)>r.random(len(s))[:,None]).argmax(1); t=TB[b,z[s]]; xx=np.log(np.where(u[s],A_U+B_U*t,A_N+B_N*t))+.45*r.standard_normal(len(s)); best=max(((fit(z[s],u[s],xx,k,sd,50),k,sd) for k in (.2,.4,.8) for sd in (.35,.45,.54)),key=lambda v:v[0][1]); p=best[0][0]
            print(nm,'selected kappa,sd',best[1:],'TV station',round(tv(lump(p),lump(ps)),3),'TV demand vs truth',round(tv(lump(dem),lump(ps)),3),'corr share within 4 min',round(np.corrcoef(smooth(lump(p)),smooth(lump(ps)))[0,1],3),'max abs err within 4 min',round(abs(smooth(lump(p))-smooth(lump(ps))).max(),3),flush=True)
    else:
        P=[]
        for y in (2021,2022,2023): zz,uu,xx,_=trips(y); s=r.choice(len(zz),25000,replace=False); P.append(lump(fit(zz[s],uu[s],xx[s],.4,.45,60)[0]))
        for i,j in ((0,1),(1,2),(0,2)): print('years',2021+i,2021+j,'TV',round(tv(P[i],P[j]),3),'corr within 4 min',round(np.corrcoef(smooth(P[i]),smooth(P[j]))[0,1],3))
        print('demand vs 2022 TV',round(tv(lump(dem),P[1]),3),'corr',round(np.corrcoef(smooth(lump(dem)),smooth(P[1]))[0,1],3))
