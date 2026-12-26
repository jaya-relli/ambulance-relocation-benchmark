"""Tables of Section 7 generated from the result files, so that no number is typed by hand. Run from revised/ or repo/."""
import os; os.makedirs('experiments/tables',exist_ok=True)
import json,os,numpy as np,pandas as pd
from scipy import stats
E='experiments/'; O='experiments/tables/'; J=lambda f:json.load(open(E+f+'.json')) if os.path.exists(E+f+'.json') else None
def eff(r,a,ref='static'): return (r[ref]['mean']-r[a]['mean'])/r[ref]['mean']*100
def ci(x): x=np.asarray(x); return stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
def sg(v,n=2):
    if abs(v)<.5*10**-n: return '0'
    return f'${v:+.{n}f}$'
NM=dict(static='Static',greedy='Greedy',full3='Full credit, $K=3$',full5='Full credit, $K=5$',aware='No credit',oracle='Foresight')
def w(f,s): open(O+f,'w',encoding='utf8').write(s); print('wrote',f)
# solvers
R=J('e3_main')
if R:
    d=pd.DataFrame(R); d['hit']=d.gap.abs()<1e-4; d['found']=d.gap.notna(); N=[4,6,8,10,15]; g=d.groupby(['arm','solver','n']); H=g.hit.mean().unstack(); F=g.found.mean().unstack(); M=g.gap.median().unstack(); rows=[]
    def blk(t,arm,sol):
        rows.append(r'\multicolumn{11}{@{}l}{\emph{%s}}\\'%t)
        for s in sol: k=(arm,s); rows.append(s+' & '+' & '.join(f'{H.loc[k,n]*100:.0f}' for n in N)+' & '+' & '.join('--' if F.loc[k,n]<=.5 else f'{abs(M.loc[k,n]):.1f}' for n in N)+r'\\')
    Q=['SA','Tabu','PT','GA','ACO','PSO']
    blk('QUBO, raw, $P_R$','raw_R',Q); blk('QUBO, raw, $P_0$','raw_stay',Q); blk('QUBO, raw, adaptive penalty','raw_adaptive',['SA','Tabu']); blk('QUBO, raw, warm start from stay-put','raw_warmQ',['SA','Tabu']); blk('QUBO with repair, $P_0$','repair_stay',Q); blk('No search','repair_random',['Random']); rows[-1]=rows[-1].replace('Random &','Random bits, repair &'); blk('Assignment search, start from stay-put','native_cold',['SA','Tabu','VNS','GA']); blk('Assignment search, start from greedy','native_warm',['SA','Tabu','VNS','GA']); blk('Heuristic references','greedy',['Greedy']); k=('staying','Stay-put'); rows.append('Stay-put & '+' & '.join(f'{H.loc[k,n]*100:.0f}' for n in N)+' & '+' & '.join(f'{M.loc[k,n]:.1f}' for n in N)+r'\\')
    w('tab_solvers.tex',r'''\begin{table}[!tp]
\caption{Solver comparison on ten random instances per size, 2\,s per instance.
Left: share of instances solved to proven optimality. Right: median gap to the
optimum in percent of $C_{\max}$ over the instances with a feasible solution; a dash
means that none was found in at least half of the instances. $P_0$ is used with
$\varepsilon=0.1m$.}\label{tab:solvers}
\scriptsize
\begin{tabular}{@{}l*{5}{r}@{\hspace{1.5em}}*{5}{r}@{}}
\toprule
 & \multicolumn{5}{c}{Optimal (\%), $n=$} & \multicolumn{5}{c}{Median gap (\%), $n=$}\\
Solver & 4 & 6 & 8 & 10 & 15 & 4 & 6 & 8 & 10 & 15\\
\midrule
'''+'\n'.join(rows)+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
# outcomes
rows=[]
for c,t in (('sf','San Francisco, $U=38$'),('si','Staten Island, $U=35$')):
    R=J('e6_main_'+c)
    if not R: rows=None; break
    rows.append(r'\multicolumn{8}{@{}l}{\emph{%s}}\\'%t)
    for a in NM:
        m={k:np.mean([r[a][k] for r in R]) for k in ('mean','p90','le8','le12','equity','reloc')}; e=[eff(r,a) for r in R]
        rows.append(f"{NM[a]} & {m['mean']:.2f} & {m['p90']:.2f} & {m['le8']*100:.2f} & {m['le12']*100:.2f} & {m['equity']:.2f} & {m['reloc']:.2f} & "+('--' if a=='static' else sg(np.mean(e))+(f' $\\pm$ {ci(e):.2f}' if ci(e)>.005 else ''))+r'\\')
    if c=='sf': rows.append(r'\midrule')
if rows: w('tab_main.tex',r'''\begin{table}[!t]
\caption{Outcomes on the held-out year 2023, mean of 20 paired replications.
Improvement is positive when the mean response time is shorter than with the static
policy; the interval is a 95\% confidence interval for simulation noise only. Moves
include returns to the home station. Area ratio: highest divided by lowest mean
response time among areas with at least 30 calls (neighbourhoods in San Francisco,
ZIP codes in Staten Island).}\label{tab:main}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Policy & Mean & P90 & $\le$8\,min & $\le$12\,min & Area & Moves per & Improvement\\
 & (min) & (min) & (\%) & (\%) & ratio & unit-day & in mean (\%)\\
\midrule
'''+'\n'.join(rows)+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
# fleet
import pickle; rows=[]; HK=json.load(open(E+'home3.json')) if os.path.exists(E+'home3.json') else None
for c,t in (('sf','San Francisco'),('si','Staten Island')):
    R=J('e6_fleet_'+c)
    if not R or not HK: rows=None; break
    rows.append(r'\multicolumn{9}{@{}l}{\emph{%s}}\\'%t)
    for U in sorted({r['U'] for r in R}):
        q=[r for r in R if r['U']==U]; e={a:np.mean([eff(r,a) for r in q]) for a in NM if a!='static'}; ve=(np.mean([r['static']['mean'] for r in q])/HK['real'][c]-1)*100
        rows.append(f"{U} & {np.mean([r['static']['util'] for r in q]):.2f} & ${ve:+.{1 if abs(ve)<10 else 0}f}$ & {HK[c][str(U)]*100:.1f} & "+' & '.join(sg(e[a]) for a in ('greedy','full3','full5','aware','oracle'))+r'\\')
    if c=='sf': rows.append(r'\midrule')
if rows: w('tab_fleet.tex',r'''\begin{table}[!t]
\caption{Fleet sweep: improvement in mean response time (\%), mean of five
replications. Validation error is the simulated static mean relative to the observed
mean. Unsaturated demand is the share of demand in zones with fewer than three home
units; if it is zero, Proposition~\ref{prop:sat} applies to the policy with full
credit and $K=3$.}\label{tab:fleet}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}rcccccccc@{}}
\toprule
 & & Validation & Unsaturated & & \multicolumn{2}{c}{Full credit} & No & Fore-\\
$U$ & Utilization & error (\%) & demand (\%) & Greedy & $K=3$ & $K=5$ & credit & sight\\
\midrule
'''+'\n'.join(rows)+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
# deployments
R=J('e6_dep_sf'); T=J('e6_retest_sf')
if R and T:
    m=lambda a,k:np.mean([r[a][k] for r in R]); rows=[]
    D=[('static','Assumed'),('M4','Coverage, 4 moves'),('Mall','Coverage, 6 moves'),('S4','Simulation, 4 moves')]
    for k,l in D:
        nm=lambda p:p if k=='static' else k+'+'+p
        rows.append(f"{l} & {m(k,'mean'):.2f} & {m(k,'le8')*100:.1f} & "+('--' if k=='static' else sg(np.mean([eff(r,k) for r in R])))+' & '+' & '.join(sg(np.mean([eff(r,nm(p),k) for r in R])) for p in ('full5','aware','oracle'))+' & '+(' & '.join(['--']*3) if k=='static' else ' & '.join(sg(np.mean([eff(r,nm(p),k) for r in T])) for p in ('full5','aware','oracle')))+r'\\')
    w('tab_control.tex',r"""\begin{table}[!t]
\caption{Fixed deployments in San Francisco and the additional value of relocation
on top of each, held-out year 2023, five paired replications. The last six columns
are improvements relative to the same fixed deployment without relocation, with the
policy parameters of Table~\ref{tab:params} and with parameters selected again on 2022 for
that deployment. Coverage: chosen by the coverage model. Full: full credit, $K=5$; None: no credit; Fore.:
foresight.}\label{tab:control}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & Mean & $\le$8\,min & Improve- & \multicolumn{3}{c}{Relocation adds (\%)} & \multicolumn{3}{c}{Retuned, adds (\%)}\\
Fixed deployment & (min) & (\%) & ment (\%) & Full & None & Fore. & Full & None & Fore.\\
\midrule
"""+'\n'.join(rows)+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
R=J('e5b')
if R:
    d=pd.DataFrame(R['ep']); d=d[d.model.isin(['original','aware'])]; rows=[]
    for (c,md),q in d.groupby(['c','model'],sort=False):
        rows.append(r'\multicolumn{11}{@{}l}{\emph{%s, %s}}\\'%(dict(sf='San Francisco',si='Staten Island')[c],dict(original='full credit, $K=3$',aware='no credit, $K=%d$'%(5 if c=='sf' else 3))[md]))
        for rho,z in q.groupby('rho'):
            rows.append(f"{rho:g} & {z.R.mean():.1f} & {z.full.mean():.0f} & {z.red.mean():.0f} & {(z.gain<1e-6).mean()*100:.0f} & {z.gain.mean():.2f} & {(z.ls_gap<1e-6).mean()*100:.0f} & {max(z.ls_gap.max(),0):.2f} & {z.t_milp.median():.0f} & {z.t_milp.max():.0f} & {z.t_ls.median():.1f}"+r'\\')
    w('tab_op.tex',r'''\begin{table}[!t]
\caption{Decisions at operational scale, 60 epochs per row. Variables: size of the
QUBO before and after removing zones without demand, saturated levels and
constraint~\eqref{eq:order}; the first count uses slack range $|A|$ in \eqref{eq:link}
and is slightly low for full credit. Gain: improvement of the exact optimum over staying put,
in percent of $C_{\max}$. Exact and largest gap refer to steepest
search.}\label{tab:op}
\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}rcccccccccc@{}}
\toprule
 & Mean & \multicolumn{2}{c}{Variables} & Staying & Gain & \multicolumn{2}{c}{Steepest search} & \multicolumn{2}{c}{Exact time (ms)} & Search\\
$\rho$ & $R_{\max}$ & before & after & optimal (\%) & (\%) & exact (\%) & gap (\%) & median & max & (ms)\\
\midrule
'''+'\n'.join(rows)+'\n\\botrule\n\\end{tabular}\n\\end{table}\n')
