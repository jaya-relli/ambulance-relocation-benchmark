"""Draw the paper figures from the result files in this folder.

Usage (any working directory):
    python make_figs.py                 all figures
    python make_figs.py fleet control   only the named ones (with or without the fig_ prefix)
    options: --data DIR (default: this folder)  --out DIR (default: figures)

Every plotted value is read from a JSON/CSV file. The observed response times used for the 10% validation
criterion come from fig_inputs.json, written by fig_inputs.py. A figure whose input is missing is skipped.
"""
import argparse, json, os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
MM = 1/25.4
FULL = 130.5            # mm, single-column text width of sn-jnl.cls (31 pc); include figures at natural size
INK, INK2, GRID, SHADE = '#191919', '#555555', '#e3e3e3', '#efefef'
# One colour per method in every figure. Variants of one method keep its hue and differ by an open marker and line style.
# Sets that share a panel pass an all-pairs colour-blindness check.
C = dict(R='#8a1c5c', C='#e0a100', stay='#00b894', staym='#00b894', unb='#777777', adaptive='#e0a100', warmQ='#191919', random='#777777', staying='#999999',
         native='#0072b2', greedy='#d55e00', full3='#0072b2', full5='#0072b2', aware='#6b2fa0', oracle='#777777', rt='#009e73', move='#0072b2', fixed='#191919')
M = dict(R='D', C='p', stay='^', staym='v', unb='X', adaptive='p', warmQ='*', random='X', staying='None', native='o', greedy='s', full3='o', full5='o', aware='D', oracle='^', rt='H', move='o', fixed='|')
D1, D2, D3 = (0, (5, 1.6)), (0, (1.2, 1.2)), (0, (4, 1.2, 1, 1.2))
LS = dict(R='-', C=D3, stay=D1, staym=D2, unb=D2, adaptive=D1, warmQ='-', random=D2, staying='-', native='-', greedy=D1, full3='-', full5=D1, aware='-', oracle=D2, rt='-', move='-')
OPEN = ('staym', 'full5')
LAB = dict(R='$P_R$', C='$P_C$', stay='$P_0$', greedy='Greedy', full3='Full credit, $K=3$', full5='Full credit, $K=5$', aware='No credit for busy units', oracle='Foresight (optimistic)', rt='Response-time policy')
RAMP = ['#cf86b1', '#a83a7b', '#5a0f3b']              # ordered shades of the P_R hue for n=2,3,4
CITY = dict(sf='San Francisco', si='Staten Island')
IMPR = 'Improvement in mean\nresponse time (%)'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 8,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold',
    'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': .6, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
    'text.color': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .5,
    'axes.axisbelow': True, 'legend.frameon': False, 'legend.handlelength': 2.6, 'lines.linewidth': 1.4,
    'lines.markersize': 4.6, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'axes.unicode_minus': True})

ARGS = None
class Missing(Exception): pass

def path(name):
    p = os.path.join(ARGS.data, name)
    if not os.path.exists(p) or os.path.getsize(p) == 0: raise Missing(name)
    return p

def load(name):
    try:
        with open(path(name)) as f: return json.load(f)
    except json.JSONDecodeError: raise Missing(name + ' (incomplete, still being written?)')

def canvas(w, h, *a, **k):
    fig, ax = plt.subplots(*a, figsize=(w*MM, h*MM), layout='constrained', **k)
    fig.get_layout_engine().set(w_pad=.02, h_pad=.02, wspace=.04, hspace=.04)
    return fig, ax

def save(fig, name):
    os.makedirs(ARGS.out, exist_ok=True)
    p = os.path.join(ARGS.out, name + '.pdf')
    fig.savefig(p, metadata={'CreationDate': None}); plt.close(fig); print('wrote', p)

def letter(ax, s, dx=-2):
    ax.annotate(f'({s})', (0, 1), (dx, 5), xycoords='axes fraction', textcoords='offset points',
                ha='right', va='bottom', fontsize=9, fontweight='bold')

def head(ax, s):
    ax.annotate(s, (.5, 1), (0, 5), xycoords='axes fraction', textcoords='offset points', ha='center', va='bottom', fontsize=8)

def style(k, **kw):
    """line/marker style of a method; the white edge keeps overlapping markers apart"""
    open_ = k in OPEN
    d = dict(color=C[k], ls=LS.get(k, '-'), marker=M[k], mfc='white' if open_ else C[k],
             mec=C[k] if open_ else 'white', mew=1. if open_ else .5)
    d.update(kw); return d

def zero(ax, axis='y'):
    (ax.axhline if axis == 'y' else ax.axvline)(0, color=INK2, lw=.9, zorder=1.5)

def wilson(k, n, z=1.959964):
    p = k/n; d = 1 + z*z/n; c = (p + z*z/2/n)/d; h = z*np.sqrt(p*(1-p)/n + z*z/4/n/n)/d
    return c - h, c + h

def observed(c):
    """observed mean and 90th percentile response time (min), full precision"""
    d = load('fig_inputs.json')[c]; return d['observed_mean'], d['observed_p90']

def eff(r, arm): return (r['static']['mean'] - r[arm]['mean'])/r['static']['mean']*100

def instance(c):
    d = load('fig_inputs.json')[c]
    return dict(fleet=d['fleet'], share=np.array(d['share']), inc=np.array(d['inc']), demand168=np.array([d['has_demand']]))

def saturated(S, U, K=3):
    """True if every zone with demand has at least K home units (same unit allocation as des.fleet)"""
    raw = S['share']*U; n = np.floor(raw).astype(int); n[np.argsort(-(raw-n), kind='stable')[:U-n.sum()]] += 1
    return bool(((n @ S['inc'].astype(int))[S['demand168'].max(0) > 0] >= K).all())

def arms_in(runs, want): return [a for a in want if runs and all(a in r for r in runs)]

# ---------------------------------------------------------------- figures
def fig_penalty():
    d = load('e1_bound.json'); q, N = d['nontriv'], d['n_nontrivial']     # instances in which moving a unit helps
    lab = dict(R='Global bound $P_R$', C='Coverage bound $P_C$', stay='Stay-put bound $P_0$')
    fig, (ax, b) = canvas(FULL, 60, 1, 2, gridspec_kw=dict(width_ratios=[1.45, 1]))
    for k in lab:
        pts = {1.: q['ok_' + k]}; pts.update({float(s.rsplit('_', 1)[1]): v for s, v in q.items() if s.startswith(f'ok_{k}_')})
        x = np.array(sorted(pts)); y = np.array([pts[v] for v in x]); lo, hi = wilson(y, N)
        ax.errorbar(x, y/N*100, yerr=np.clip([(y/N-lo)*100, (hi-y/N)*100], 0, None), label=lab[k], elinewidth=.8, capsize=2, clip_on=False, zorder=3, **style(k))
    ax.set_xscale('log'); ax.set_xticks(x, [f'{v:g}' for v in x]); ax.minorticks_off(); ax.set_xlim(x[0]*.92, 1.08)
    ax.set_ylim(0, 103); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel('Penalty as a multiple of the bound'); ax.set_ylabel('Instances solved exactly (%)')
    ax.legend(loc='lower right', borderaxespad=.1)
    for y, k in zip((2, 1, 0), lab):
        me, _, mx = d[f'ratio_{k}_nontriv'] if k != 'R' else (1., 1., 1.)
        b.plot([me*100, mx*100], [y, y], color=C[k], lw=1.4, zorder=2); b.plot(mx*100, y, '|', ms=7, mew=1.4, color=C[k], zorder=3)
        b.plot(me*100, y, marker=M[k], ms=6, color=C[k], mec='white', mew=.5, ls='none', zorder=4, clip_on=False)
        if k != 'R': b.annotate(f'{me*100:.0f}', (me*100, y), (0, 5), textcoords='offset points', ha='center', va='bottom', fontsize=7.5); b.annotate(f'max. {mx*100:.0f}', (mx*100, y), (0, 5), textcoords='offset points', ha='center', va='bottom', fontsize=7.5)
        else: b.annotate('100', (100, y), (0, 5), textcoords='offset points', ha='center', va='bottom', fontsize=7.5)
    b.set_yticks((2, 1, 0), [LAB[k] for k in lab]); b.set_ylim(-.5, 2.6); b.set_xlim(0, 105); b.set_xticks(range(0, 101, 25)); b.grid(axis='y', visible=False)
    b.tick_params(axis='y', length=0); b.set_xlabel('Size of the bound (% of $P_R$)'); letter(ax, 'a'); letter(b, 'b')
    save(fig, 'fig_penalty')

def fig_hardware():
    no = load('e2_noise.json'); ch = load('e2_chain.json'); ch = pd.DataFrame(ch['chain'] if isinstance(ch, dict) else ch); ch = ch[ch.emb.astype(bool)]
    fig = plt.figure(figsize=(FULL*MM, 116*MM), layout='constrained'); fig.get_layout_engine().set(w_pad=.02, h_pad=.02, wspace=.05, hspace=.06)
    q = fig.subplot_mosaic([['a', 'a'], ['b', 'c']]); ax = [q[k] for k in 'abc']; a = ax[0]
    for key, k, lab in (('R', 'R', '$P_R$'), ('C', 'C', '$P_C$'), ('P0+0.001m', 'stay', '$P_0$, $\\varepsilon=0.001\\,m$'), ('P0+1.0m', 'staym', '$P_0$, $\\varepsilon=m$'), ('unb', 'unb', 'Unbalanced')):
        s = sorted(float(v.split('|')[1]) for v in no if v.startswith(key + '|') and not v.endswith('dr'))
        if s: a.plot(range(len(s)), [no[f'{key}|{v}'][0]*100 for v in s], label=lab, clip_on=False, zorder=3, **style(k)); xs = s
    mo = load('e11_noise.json'); a.plot(range(len(xs)), [np.mean([r[f'pruned|{v}'][0] for r in mo])*100 for v in xs], label='Move encoding', clip_on=False, zorder=4, **style('move'))
    a.set_xticks(range(len(xs)), [f'{v*100:g}' for v in xs]); a.set_ylim(0, 103); a.set_yticks(range(0, 101, 20)); a.set_xlabel('Coefficient noise $\\sigma$ (% of maximum)')
    a.set_ylabel('Ground state is\noptimal (%)'); a.legend(loc='lower left', borderaxespad=.4, labelspacing=.35)
    for a, col, lab in ((ax[1], 'cbf', 'Broken chains (%)'), (ax[2], 'feas', 'Feasible samples (%)')):
        for i, (n, g) in enumerate(ch.groupby('n')):
            for bd, dx in (('R', -.03), ('staym', .03)):
                w = g[g.bound == bd].groupby('mult')[col].agg(['mean', 'min', 'max'])*100
                if w.empty: continue
                x = w.index.values + (i-1)*.012 + dx; l = ['-', D1, D2][i]; mk = 'osD'[i]
                if bd == 'R': a.errorbar(x, w['mean'], yerr=[w['mean']-w['min'], w['max']-w['mean']], color=RAMP[i], marker=mk, mec='white', mew=.5, ls=l, elinewidth=.7, capsize=1.8,
                                         zorder=3, clip_on=False, label=f'$n={n}$ ({g.drop_duplicates("seed").qubits.mean():.0f} qubits)')
                else: a.plot(x, w['mean'], ls='none', marker=mk, mfc='white', mec=RAMP[i], mew=.9, ms=3.6, zorder=4, clip_on=False)
        t = sorted(ch.mult.unique()); a.set_xticks(t, [f'{v:g}' for v in t]); a.set_xlabel('Chain-strength multiplier'); a.set_ylabel(lab); a.set_ylim(0, None)
    h, l = ax[1].get_legend_handles_labels()
    ax[1].legend(h, l, loc='upper right', borderaxespad=0, title='Filled: $P_R$; open: $P_0$, $\\varepsilon=m$', title_fontsize=7.5, alignment='right')
    for a, s in zip(ax, 'abc'): letter(a, s)
    save(fig, 'fig_hardware')

def fig_solvers():
    d = pd.DataFrame(load('e3_main.json')); d['found'] = d.gap.notna()*100.; d['gap'] = d.gap.astype(float)
    ns = sorted(d.n.unique()); X = np.arange(len(ns)); full = {'Tabu': 'Tabu search'}
    ser = lambda col, how, **k: d[np.logical_and.reduce([d[c] == v for c, v in k.items()])].groupby('n')[col].agg(how).reindex(ns)
    # worst case over all feasible searches and both starts, so that the line cannot flatter them
    fe = d[d.arm.str.startswith('native')].groupby(['arm', 'solver', 'n']).gap.median().groupby('n').max().reindex(ns)
    P = [(s, ('R', 'stay'), full.get(s, s)) for s in ('ACO', 'GA', 'PSO', 'PT')]
    for s in ('SA', 'Tabu'): P += [(s, ('R', 'stay'), full.get(s, s)), (s, ('staym', 'adaptive', 'warmQ'), full.get(s, s) + ',\nvariants')]
    fig = plt.figure(figsize=(FULL*MM, 149*MM), layout='constrained'); fig.get_layout_engine().set(w_pad=.02, h_pad=.02, wspace=.03, hspace=.03)
    blocks = fig.subfigures(2, 1, hspace=.02); A, B = (f.subplots(2, 4, sharex=True, sharey=True) for f in blocks)
    ms = dict(ms=4.2, lw=1.2, clip_on=False)
    for j, (s, arms, name) in enumerate(P):
        a, b = A.flat[j], B.flat[j]; var = 'staym' in arms
        for i, k in enumerate(arms):
            z = dict(zorder=4+i, **{**ms, **({'ms': 6.5} if k == 'warmQ' else {})})
            a.plot(X, ser('found', 'mean', solver=s, arm='raw_' + k), **style(k, **z)); b.plot(X, ser('gap', 'median', solver=s, arm='repair_' + k), **style(k, **z))
        b.plot(X, ser('gap', 'median', arm='repair_random'), **style('random', zorder=3, **ms))
        if var: b.plot(X, ser('gap', 'median', arm='staying'), **style('staying', zorder=2, lw=2.4, alpha=.6, clip_on=False))
        else: b.plot(X, ser('gap', 'median', arm='greedy'), **style('greedy', zorder=3, **{**ms, 'ms': 3.6}))
        b.plot(X, fe, **style('native', zorder=9, **{**ms, 'ms': 3.6}))
        for q in (a, b): head(q, name); q.set_xticks(X, ns)
    A[0, 0].set_ylim(0, 103); A[0, 0].set_yticks(range(0, 101, 25)); B[0, 0].set_ylim(0, None)
    for G in (A, B): G[0, 0].set_xlim(-.3, len(ns)-.7)
    blocks[0].supylabel('Without repair: instances with\na feasible solution (%)', fontsize=8, multialignment='center')
    blocks[1].supylabel('With repair:\nmedian scaled gap (%)', fontsize=8, multialignment='center'); blocks[1].supxlabel('Instance size $n$ (units = stations)', fontsize=8)
    letter(A[0, 0], 'a', -14); letter(B[0, 0], 'b', -14)
    key = dict(R='QUBO, $P_R$', stay='QUBO, $P_0$, $\\varepsilon=0.1\\,m$', staym='QUBO, $P_0$, $\\varepsilon=m$', adaptive='QUBO, adaptive penalty', warmQ='QUBO, warm start',
               random='Random bits + repair', greedy='Greedy', staying='Stay-put', native='Feasible search')
    fig.legend([Line2D([], [], **style(k, **({'lw': 2.4, 'alpha': .6} if k == 'staying' else {'ms': 6.5 if k == 'warmQ' else 4.2, 'lw': 1.2}))) for k in key], key.values(),
               loc='outside upper center', ncol=3, columnspacing=1.6, labelspacing=.3)
    save(fig, 'fig_solvers')

POL = ('rt', 'full3', 'full5', 'aware', 'oracle', 'greedy')
def fig_fleet():
    R = {c: load(f'e6_fleet_{c}.json') for c in ('sf', 'si')}
    for c in R:
        new = {(r['U'], r['seed']): r for r in load(f'e6_rt_fleet_{c}.json')}
        for r in R[c]: assert abs(r['static']['mean']-new[r['U'], r['seed']]['static']['mean']) < 1e-9; r['rt'] = new[r['U'], r['seed']]['rt']
    pol = [p for p in POL if all(arms_in(r, [p]) for r in R.values())]
    if not pol: raise Missing('e6_fleet_*.json has no policy arms')
    fig, ax = canvas(FULL, 92, 1, 2, sharey=True)
    for a, c, s in zip(ax, R, 'ab'):
        S = instance(c); m0, p0 = observed(c)
        g = pd.DataFrame([dict(U=r['U'], util=r['static']['util']*100, em=(r['static']['mean']/m0-1)*100, ep=(r['static']['p90']/p0-1)*100, **{k: eff(r, k) for k in pol}) for r in R[c]]).groupby('U')
        mu = g.mean(); U = mu.index.values; ok = ((mu.em.abs() < 10) & (mu.ep.abs() < 10)).values; sat = np.array([saturated(S, int(u)) for u in U])
        print(' ', c, 'fleet sizes meeting the 10% criterion:', U[ok].tolist(), '| saturated for K=3:', U[sat].tolist())
        ed = np.r_[U[0]-2, (U[1:]+U[:-1])/2, U[-1]+2]
        for i in range(len(U)):
            if ok[i]: a.axvspan(ed[i], ed[i+1], color=SHADE, lw=0, zorder=0)
            if sat[i]: a.axvspan(ed[i], ed[i+1], 0, .022, color=INK2, lw=0, zorder=2)
        a.axvline(S['fleet'], color=INK2, lw=.8, ls=(0, (1, 1.5)), zorder=1); zero(a)
        for i, k in enumerate(pol):
            q = g[k].agg(['mean', 'min', 'max']); dx = (i-(len(pol)-1)/2)*.3
            a.errorbar(U+dx, q['mean'], yerr=[q['mean']-q['min'], q['max']-q['mean']], elinewidth=.7, capsize=1.5, zorder=3+.1*i, **style(k, ms=4, lw=1.2))
        a.set_xticks(U, [f'{u}\n{v:.0f}' for u, v in zip(U, mu.util)]); a.set_xlim(ed[0], ed[-1]); a.grid(axis='x', visible=False)
        if c == 'sf': a.annotate('Fleet size $U$\nUtilization (%)', (0, 0), (-3, -5.2), xycoords='axes fraction', textcoords='offset points', ha='right', va='top', fontsize=7.2, linespacing=1.23)
        letter(a, s); head(a, CITY[c])
    ax[0].set_ylabel(IMPR); ax[1].tick_params(labelleft=True)
    fig.legend([Line2D([], [], **style(k, ms=4, lw=1.2)) for k in pol] + [Patch(fc=SHADE, ec='#bbbbbb', lw=.5), Line2D([], [], color=INK2, lw=2.6), Line2D([], [], color=INK2, lw=.8, ls=(0, (1, 1.5)))],
               [LAB[k] for k in pol] + ['Meets 10% validation criterion', 'Saturated for $K=3$', 'Base fleet'], loc='outside upper center', ncol=3, columnspacing=1.3, labelspacing=.3)
    save(fig, 'fig_fleet')

UTIL_POLICY = 'rt'      # policy shown against utilization in fig_uncertainty
def fig_uncertainty():
    D = {}
    for c in ('sf', 'si'):
        try: D[c] = pd.read_csv(path(f'e10_lhs_{c}.csv'))
        except (Missing, pd.errors.EmptyDataError) as e: print('  fig_uncertainty: no', e, '- drawing without', CITY[c])
    if not D: raise Missing('e6_lhs_sf.csv, e6_lhs_si.csv')
    pol = [p for p in ('rt', 'full3', 'aware', 'oracle', 'greedy') if all(p in d for d in D.values())]
    fig, ax = canvas(FULL, 14 + 66*len(D), len(D), 2, squeeze=False, sharex='col', gridspec_kw=dict(width_ratios=[1.35, 1]))
    rng = np.random.default_rng(0)      # vertical jitter only
    short = dict(rt='Response-time\npolicy', full3='Full credit,\n$K=3$', full5='Full credit,\n$K=5$', aware='No credit for\nbusy units', oracle='Foresight\n(optimistic)', greedy='Greedy')
    for i, (c, d) in enumerate(D.items()):
        ok = (d.verr.abs() < 10) & (d.verr90.abs() < 10); a, b = ax[i]; zero(a, 'x'); top = 2.5*(len(pol)-1)+1.2
        a.annotate('No effect', (1.01, 1), xycoords='axes fraction', xytext=(0, 5), textcoords='offset points', ha='left', va='bottom', fontsize=7, color=INK2)
        for r, k in enumerate(pol):
            y0 = 2.5*(len(pol)-1-r)
            for f, m, y in ((True, ok, y0+1.1), (False, ~ok, y0)):
                v = d[k][m].values
                if not len(v): continue
                a.scatter(v, y + .1 + rng.permutation(np.linspace(-.27, .27, len(v))), s=9, marker=M[k], fc=C[k] if f else 'none', ec='white' if f else C[k], lw=.3 if f else .55, zorder=3, clip_on=False)
                q = np.percentile(v, [5, 50, 95]); yb = y - .33
                a.plot(q[[0, 2]], [yb, yb], color=INK, lw=.9, zorder=4, solid_capstyle='butt'); a.plot(q[1], yb, marker='|', ms=5.5, mew=1.7, color=INK, zorder=5)
                a.annotate(f'{int((np.abs(v) < 1e-9).sum())}/{len(v)}', (1.01, y), xycoords=('axes fraction', 'data'), ha='left', va='center', fontsize=7, color=INK2)
        a.set_yticks([2.5*(len(pol)-1-r)+.55 for r in range(len(pol))], [short[k] for k in pol]); a.set_ylim(-.6, top+.45); a.grid(axis='y', visible=False)
        a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, integer=True))
        k = UTIL_POLICY; zero(b); u = d.util*100
        b.scatter(u[~ok], d[k][~ok], s=12, marker=M[k], fc='none', ec=C[k], lw=.6, zorder=3); b.scatter(u[ok], d[k][ok], s=15, marker=M[k], fc=C[k], ec='white', lw=.4, zorder=4)
        b.set_ylabel('Improvement (%),\n' + LAB[k][0].lower() + LAB[k][1:]); letter(a, 'abcd'[2*i], -40); letter(b, 'abcd'[2*i+1], -8); head(a, CITY[c]); head(b, CITY[c])
        for q in (a, b): q.tick_params(labelbottom=True)
    lim = [q.get_ylim() for q in ax[:, 1]]
    for q in ax[:, 1]: q.set_ylim(min(v[0] for v in lim), max(v[1] for v in lim))
    ax[-1, 0].set_xlabel(IMPR.replace('\n', ' ')); ax[-1, 1].set_xlabel('Fleet utilization (%)')
    mk = dict(ls='none', marker='o', ms=4.2, color=INK2)
    fig.legend([Line2D([], [], **mk), Line2D([], [], mfc='none', **mk), Line2D([], [], color=INK, lw=.9, marker='|', ms=5.5, mew=1.7)], ['Validated setting', 'Not validated', 'Median and 5th to 95th percentile'], loc='outside upper center', ncol=3, columnspacing=1.6)
    save(fig, 'fig_uncertainty')

def fig_control():
    R = load('e6_rt_dep_sf.json'); mv = load('e12_deps.json')['moved']; e = lambda k: np.array([eff(r, k) for r in R])
    rows = [('assumed', 'Assumed deployment'), ('cov4', 'Coverage model, limited'), ('cov6', 'Coverage model'), ('sim4', 'Simulation, short list'), ('model', 'Response-time model'), ('frozen', 'Frozen average of the policy'), ('best', 'Simulation, full search')]
    fig, ax = canvas(FULL, 26 + 7*len(rows)); zero(ax, 'x')
    for y, (k, lab) in zip(range(0, -len(rows), -1), rows):
        v, w = e(k).mean(), e(k + '+sel')
        ax.plot([v, w.mean()], [y, y], color=C['rt'], lw=1.3, zorder=2); ax.plot([v]*2, [y-.3, y+.3], color=C['fixed'], lw=2.2, zorder=4, solid_capstyle='butt')
        ax.errorbar(w.mean(), y, xerr=[[w.mean()-w.min()], [w.max()-w.mean()]], color=C['rt'], elinewidth=.8, zorder=3); ax.plot(w.mean(), y, zorder=5, **style('rt', ls='none', ms=6))
    ax.set_yticks(range(0, -len(rows), -1), [f'{l} ({mv[k]})' if mv[k] else l for k, l in rows]); ax.set_ylim(-len(rows)+.4, .6)
    ax.grid(axis='y', visible=False); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.margins(x=.03)
    fig.supxlabel('Improvement in 2023 mean response time over the assumed static deployment (%)', fontsize=8)
    fig.legend([Line2D([], [], color=C['fixed'], ls='none', marker='|', ms=8, mew=2), Line2D([], [], **style('rt', ls='none', ms=6))], ['Fixed deployment, no relocation', 'Same start, with the response-time policy'], loc='outside upper center', ncol=2, columnspacing=1.6, handletextpad=.3, handlelength=1.6)
    save(fig, 'fig_control')

FIGS = {f.__name__: f for f in (fig_penalty, fig_hardware, fig_solvers, fig_fleet, fig_uncertainty, fig_control)}
if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('figures', nargs='*'); ap.add_argument('--data', default=HERE); ap.add_argument('--out', default=os.path.join(HERE, '..', 'figures'))
    ARGS = ap.parse_args(); want = [('' if f.startswith('fig_') else 'fig_') + f.removesuffix('.pdf') for f in ARGS.figures] or list(FIGS)
    bad = [f for f in want if f not in FIGS]
    if bad: sys.exit(f'unknown figure(s) {bad}; choose from {list(FIGS)}')
    for f in want:
        try: FIGS[f]()
        except Missing as e: print(f'skipped {f}: input not available: {e}')
