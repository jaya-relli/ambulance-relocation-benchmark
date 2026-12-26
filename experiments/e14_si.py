"""E14 (Staten Island): fixed deployments from the response-time model and from the frozen policy average, and the policy on top of them. Test 2023."""
from e12_dep import *
if __name__=='__main__':
    c='si'; Pn=int(sys.argv[1]); p=pick('rt_tune_'+c)[0]; B=len(L(c)['T0']); b0=np.bincount(L(c)['bases'],minlength=B); D={'model':model_dep(c),'frozen':frozen(c,p),'best':fixd(c)}; D={k:[int(x) for x in v] for k,v in D.items()}
    print('units moved',{k:int((np.bincount(v,minlength=B)-b0).clip(0).sum()) for k,v in D.items()}); arms={'static':{}}
    for k,b in D.items(): arms[k]=dict(b=b); arms[k+'+sel']=dict(p,b=b)
    R=job([dict(c=c,seed=s,arms=arms) for s in range(20)],'rt_dep_si',Pn); table(R,arms); ks=list(arms)[1:]; table(R,ks,{a:a.split('+')[0] for a in ks})
