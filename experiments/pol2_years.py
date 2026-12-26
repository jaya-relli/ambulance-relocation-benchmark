"""The selected policies on every year. 2019, 2020 and 2023 were not used for any selection. usage: pol2_years.py PROCS"""
import sys; from pol2_test import *
KEEP=['posts by demand','optimized posts','freed units, response-time','hourly moves, response-time','freed units, coverage','hourly moves, coverage']; YS=(2019,2020,2021,2022,2023)
def job(a):
    y,n,e=a
    if y not in Q._c: Q._c.clear(); Q._c[y]=Sim(get(y),TR)
    if 2022 not in Q._c: Q._c[2022]=Sim(T22,TR)
    return y,n,e,Q.score(y,(e,),**SEL[n])[0]
if __name__=='__main__':
    for y in YS: S=get(y); print(y,'jobs',len(S['tc']),'mean on duty (30 min pads)',round((S['db']-S['da']).sum()/525600,1),'busy share',round((S['svc']+9).sum()/(S['db']-S['da']).sum(),2),'observed mean',round(S['obs'][S['meas']].mean(),2),flush=True)
    J=[(y,n,e) for y in YS for n in KEEP for e in (1000,1001,1002)]
    with Pool(int(sys.argv[1])) as pool: R=pool.map(job,J,chunksize=3)
    json.dump(R,open('experiments/pol2_years.json','w'))
    for y in YS:
        ref=np.array([r[3]['mean'] for r in R if r[0]==y and r[1]=='optimized posts'])
        for n in KEEP: x=np.array([r[3]['mean'] for r in R if r[0]==y and r[1]==n]); print(y,f'{n:30s} {x.mean():6.2f} {((1-x/ref)*100).mean():+6.2f}%',np.round((1-x/ref)*100,2),'moves',round(np.mean([r[3]['moves'] for r in R if r[0]==y and r[1]==n]),0))
