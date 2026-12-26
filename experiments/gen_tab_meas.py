"""Table of the measured San Francisco system from pol2_test_main.json. Run from repo/."""
import os; os.makedirs('experiments/tables',exist_ok=True)
import json,numpy as np
R=json.load(open('experiments/pol2_test_main.json')); N=[('Estimated posts and dispatch choice','as run (places and choice from logs)'),('Estimated posts, closest unit sent','places from logs, closest unit'),None,('Fixed posts by demand','posts by demand'),('Fixed posts, optimized','optimized posts'),('Coverage, freed units only','freed units, coverage'),('Coverage, half-hourly moves','hourly moves, coverage'),('Response time, freed units only','freed units, response-time'),('Response time, half-hourly moves','hourly moves, response-time'),(r'\quad same, from posts by demand','hourly moves from demand posts')]
g=lambda n,k:np.array([r[3][k] for r in sorted(R,key=lambda r:r[2]) if r[1]==n]); ref=g('optimized posts','mean'); L=[]
for x in N:
    if x is None: L.append(r'\midrule'); continue
    m=g(x[1],'mean'); d=(1-m/ref)*100; ci=2.262*d.std(ddof=1)/len(d)**.5
    L.append(' & '.join([x[0],f'{m.mean():.2f}','--' if x[1]=='optimized posts' else f'${d.mean():+.2f}\\pm{ci:.2f}$']+[f"{g(x[1],k).mean():.{p}f}" for k,p in (('p90',1),('urg',2),('nor',2),('le8u',1),('moves',0))])+r'\\')
T=r'''\begin{table}[!t]
\caption{\capMeas}\label{tab:meas}
\footnotesize\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
 & Mean & Change & P90 & Urgent & Other & Urgent $\le8$ & Moves\\
Policy & (min) & (\%) & (min) & (min) & (min) & min (\%) & per day\\
\midrule
Observed & 13.02 & & 22.8 & 10.10 & 16.69 & 45.1 & \\
\midrule
'''+'\n'.join(L)+'\n'+r'''\botrule
\end{tabular}
\end{table}
'''
open('experiments/tables/tab_meas.tex','w',newline='\n').write(T); print(T)
R=json.load(open('experiments/pol2_years.json')); Y=(2019,2020,2021,2022,2023); f=lambda y,n,k='mean':np.array([r[3][k] for r in R if r[0]==y and r[1]==n]); L=[]
L.append('Optimized fixed posts, mean (min) & '+' & '.join(f"{f(y,'optimized posts').mean():.2f}" for y in Y)+r'\\'); L.append(r'\midrule')
for lab,n in (('Fixed posts by demand','posts by demand'),('Response time, freed units only','freed units, response-time'),('Response time, half-hourly moves','hourly moves, response-time'),('Coverage, freed units only','freed units, coverage'),('Coverage, half-hourly moves','hourly moves, coverage')):
    L.append(lab+' & '+' & '.join(f"${((1-f(y,n)/f(y,'optimized posts'))*100).mean():+.1f}$" for y in Y)+r'\\')
T=r'''\begin{table}[!t]
\caption{\capYears}\label{tab:years}
\footnotesize
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Policy & 2019 & 2020 & 2021 & 2022 & 2023\\
\midrule
'''+'\n'.join(L)+'\n'+r'''\botrule
\end{tabular}
\end{table}
'''
open('experiments/tables/tab_years.tex','w',newline='\n').write(T); print(T)
