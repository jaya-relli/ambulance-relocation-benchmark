"""Tables of the move encoding and the response-time policy (E9-E12). Run after gen_tab2.py from repo/. Also merges the new policy into tab_main and tab_fleet and replaces tab_control."""
import os; os.makedirs('experiments/tables',exist_ok=True)
import json,re,numpy as np,pandas as pd
from scipy import stats
X='experiments/'; O='experiments/tables/'; J=lambda f:json.load(open(X+f+'.json'))
def w(f,t): open(O+f,'w',encoding='utf8').write(t); print('wrote',f)
def sg(v,d=2): s=f'{v:+.{d}f}'; return '0' if float(s)==0 else f'${s}$'
imp=lambda r,a,k='mean',ref='static':(r[ref][k]-r[a][k])/r[ref][k]*100
def ci(e): return stats.t.ppf(.975,len(e)-1)*np.std(e,ddof=1)/len(e)**.5
# --- solvers on the move encoding
d=pd.DataFrame(J('e9_main')); d['hit']=d.gap.abs()<1e-4; N=[4,6,8,10,15]; S=[('SA','SA'),('Tabu','Tabu'),('PT','PT'),('GA','GA'),('ACO','ACO'),('PSO','PSO')]; C=[('Random','Random pairs'),('Pairs','All pairs')]
def row(k,l): q=d[d.solver==k].groupby('n'); return l+' & '+' & '.join(f'{q.hit.mean()[n]*100:.0f}' for n in N)+' & '+' & '.join(f'{max(0,q.gap.median()[n]):.1f}' for n in N)+' & '+' & '.join(f'{d[(d.solver==k)&(d.qubos>0)&(d.n==n)].feas.mean()*100:.0f}' for n in N)+r'\\'
v=d[d.solver=='SA'].groupby('n')[['v0','slackvars']].median(); print(v)
w('tab_move.tex',r'''\begin{table}[!t]
\caption{Generic solvers on the move encoding with re-centring (Algorithm~\ref{alg:recentre}), without a
repair step. Instances and time limit are those of Table~\ref{tab:solvers}. Feasible: mean share of QUBO samples
that are feasible, over instances in which at least one move is useful. Variables: median number in the first QUBO; the move encoding needs up to four more bits for the move limit.}\label{tab:move}
\scriptsize\setlength{\tabcolsep}{1.9pt}
\begin{tabular}{@{}l*{5}{r}@{\hspace{.8em}}*{5}{r}@{\hspace{.8em}}*{5}{r}@{}}
\toprule
 & \multicolumn{5}{c}{Optimal (\%), $n=$} & \multicolumn{5}{c}{Median gap (\%), $n=$} & \multicolumn{5}{c}{Feasible (\%), $n=$}\\
Solver & 4 & 6 & 8 & 10 & 15 & 4 & 6 & 8 & 10 & 15 & 4 & 6 & 8 & 10 & 15\\
\midrule
\multicolumn{16}{@{}l}{\emph{QUBO solvers, raw samples}}\\
'''+'\n'.join(row(*s) for s in S)+'\n'+r'\multicolumn{16}{@{}l}{\emph{Classical controls: random or all pairs of moves}}\\'+'\n'+'\n'.join(row(*s) for s in C)+'\n\\midrule\n'+
r'\multicolumn{6}{@{}l}{Variables, move encoding} & '+' & '.join(f'{v.v0[n]:.0f}' for n in N)+r' &&&&&\\'+'\n'+r'\multicolumn{6}{@{}l}{Variables, slack encoding} & '+' & '.join(f'{v.slackvars[n]:.0f}' for n in N)+r' &&&&&\\'+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
# --- main table
t=open(O+'tab_main.tex',encoding='utf8').read(); t=re.sub(r'(Response time|Best fixed deployment) &.*\n','',t); M={c:J('e6_rt_main_'+c) for c in ('sf','si')}
for c in M:
    old={r['seed']:r for r in J('e6_main_'+c)}; assert all(abs(r['static']['mean']-old[r['seed']]['static']['mean'])<1e-9 for r in M[c]) and len(M[c])==20
def mr(c,a,l): R=M[c]; m=lambda k:np.mean([r[a][k] for r in R]); e=[imp(r,a) for r in R]; return f"{l} & {m('mean'):.2f} & {m('p90'):.2f} & {m('le8')*100:.2f} & {m('le12')*100:.2f} & {m('equity'):.2f} & {m('reloc'):.2f} & {sg(np.mean(e))} $\\pm$ {ci(e):.2f}"+r'\\'+'\n'
p=t.split('\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Staten'); assert len(p)==2; t=p[0]+mr('sf','rt','Response time')+mr('sf','FIX','Best fixed deployment')+'\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Staten'+p[1].replace('\\botrule',mr('si','rt','Response time')+mr('si','FIX','Best fixed deployment')+'\\botrule'); w('tab_main.tex',t)
# --- ablation
for c in M:   # coverage policy with its return rule selected on 2022 (E13)
    F_={r['seed']:r for r in J('e6_fair_test_'+c)}
    for r in M[c]: assert abs(F_[r['seed']]['static']['mean']-r['static']['mean'])<1e-9; r['full']=F_[r['seed']]['full']
A=[('rt','As selected'),('rt_uniformq','Same busy probability for all units'),('rt_idleonly',r'Idle units only ($\alpha=1$)'),('rt_return4h','Forced return after 4 h'),('cover_noreturn','No-credit coverage, no forced return'),('full','Full-credit coverage, tuned return rule'),('rt_mix25',r'Cost with $\beta=0.25$'),('rt_mix50',r'Cost with $\beta=0.5$'),('rt_le8',r'Cost with $\beta=1$')]
rows=[]
for k,l in A:
    if k=='rt_mix25': rows.append(r'\midrule')
    rows.append(l+' & '+' & '.join(' & '.join([sg(np.mean([imp(r,k) for r in M[c]])),sg(np.mean([imp(r,k,'p90') for r in M[c]])),sg(np.mean([(r[k]['le8']-r['static']['le8'])*100 for r in M[c]]))]) for c in M)+r'\\')
w('tab_abl.tex',r'''\begin{table}[!t]
\caption{Variants of the response-time policy, 2023, 20 paired replications, against the static policy.
Mean, P90: improvement (\%). $\le$8: change of the share of calls reached within 8 minutes (percentage points). The
weight $\beta$ of late calls in the cost is defined in \eqref{eq:cost}.}\label{tab:abl}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{San Francisco} & \multicolumn{3}{c}{Staten Island}\\
Variant & Mean & P90 & $\le$8 & Mean & P90 & $\le$8\\
\midrule
'''+'\n'.join(rows)+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
# --- fleet: extra column
t=open(O+'tab_fleet.tex',encoding='utf8').read()
if 'Resp.' not in t:
    F={c:J('e6_rt_fleet_'+c) for c in M}; c='sf'; out=[]
    for ln in t.split('\n'):
        if 'Staten' in ln: c='si'
        m=re.match(r'(\d+) & .*\\\\$',ln)
        if m:
            q=[r for r in F[c] if r['U']==int(m[1])]; o={r['seed']:r for r in J('e6_fleet_'+c) if r['U']==int(m[1])}; assert len(q)==5 and all(abs(r['static']['mean']-o[r['seed']]['static']['mean'])<1e-9 for r in q); ln=ln[:-2]+' & '+sg(np.mean([imp(r,'rt') for r in q]))+r'\\'
        out.append(ln)
    t='\n'.join(out).replace('@{}rcccccccc@{}','@{}rccccccccc@{}').replace(r'\multicolumn{9}',r'\multicolumn{10}').replace(r'& No & Fore-\\',r'& No & Fore- & Resp.\\').replace(r'& credit & sight\\',r'& credit & sight & time\\'); w('tab_fleet.tex',t)
# --- deployments
R=J('e6_rt_dep_sf'); mv=J('e12_deps')['moved']; m=lambda a,k:np.mean([r[a][k] for r in R]); D=[('assumed','Assumed'),('cov4','Coverage, limited'),('cov6','Coverage model'),('sim4','Simulation, short list'),('model','Response-time model'),('frozen','Frozen policy average'),('best','Simulation, full search')]
w('tab_control.tex',r'''\begin{table}[!t]
\caption{Fixed deployments in San Francisco and the additional value of the response-time policy on each, 2023, five paired
replications. Moved: units whose home station differs from the assumed deployment. Gain: improvement of the mean over the assumed
deployment. The last three columns add relocation: mean (min) with the policy of Table~\ref{tab:main}, its gain (\%) over the same fixed
deployment, and the gain (\%) with parameters selected again on 2022 for that deployment.}\label{tab:control}
\scriptsize\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & & Mean & $\le$8\,min & Area & Gain & \multicolumn{3}{c}{With relocation}\\
Fixed deployment & Moved & (min) & (\%) & ratio & (\%) & mean & adds & retuned\\
\midrule
'''+'\n'.join(f"{l} & {mv[k]} & {m(k,'mean'):.2f} & {m(k,'le8')*100:.1f} & {m(k,'equity'):.1f} & {'--' if k=='assumed' else sg(np.mean([imp(r,k) for r in R]))} & {m(k+'+sel','mean'):.2f} & {sg(np.mean([imp(r,k+'+sel',ref=k) for r in R]))} & {'--' if k=='assumed' else sg(np.mean([imp(r,k+'+ret',ref=k) for r in R]))}"+r'\\' for k,l in D)+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
