"""Figures and tables of the SIGLE paper from the pickles written by run_paper_experiments.py.

    python make_paper_figures.py --res results --out figures

Every figure is written as PDF (for LaTeX) and PNG. Summary tables are written as CSV next to them.
Missing groups are skipped with a message, so this can be run while jobs are still running.
"""
import argparse
import csv
import glob
import os
import pickle
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats

ALPHA_IDX = 1   # ALPHAS = [0.01, 0.05, 0.1] in run_paper_experiments.py

# Colour = method family (validated categorical palette), linestyle/marker = variant within a family.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY = "#6b6b6b"
STYLE = {
    'SIGLE-sel':        dict(color=BLUE, ls='-', marker='o', label='SIGLE (selected)'),
    'SIGLE-sat':        dict(color=BLUE, ls='--', marker='s', label='SIGLE (saturated)'),
    'SIGLE-sel-1':      dict(color=BLUE, ls=':', marker='^', label='SIGLE-1 (one coordinate)'),
    'SIGLE-sel-max':    dict(color=BLUE, ls='-.', marker='D', label='SIGLE-max'),
    'SIGLE-sel-full':   dict(color=MAGENTA, ls='-', marker='o', label='SIGLE (selected), full cov.'),
    'SIGLE-sat-full':   dict(color=MAGENTA, ls='--', marker='s', label='SIGLE (saturated), full cov.'),
    'SIGLE-sel-chi2':   dict(color=BLUE, ls='-', marker='o', label=r'SIGLE (selected), $\chi^2$ calib.'),
    'SIGLE-sat-chi2':   dict(color=BLUE, ls='--', marker='s', label=r'SIGLE (saturated), $\chi^2$ calib.'),
    'TT-1':             dict(color=ORANGE, ls='-', marker='v', label='TT-1'),
    'TT-Bonferroni':    dict(color=ORANGE, ls='--', marker='<', label='TT-Bonferroni'),
    'Score-1':          dict(color=AQUA, ls='-', marker='>', label=r'Score-1: $|x_j^\top(Y-\tilde\pi)|$'),
    'Score-max':        dict(color=AQUA, ls='--', marker='p', label='Score-max'),
    'Score-unweighted': dict(color=AQUA, ls=':', marker='h', label='Score, unweighted'),
    'Intercept':        dict(color=YELLOW, ls='-', marker='x', label=r'Old weak learner $\sum_i y_i$'),
    'NP-oracle':        dict(color=GREY, ls='-', marker=None, label='NP oracle (conditional)'),
    'Naive':            dict(color=RED, ls='-', marker='*', label='Naive (ignores selection)'),
    'Split-1/2':        dict(color=VIOLET, ls='-', marker='P', label='Data splitting (1/2)'),
    'Oracle-unconditional': dict(color=GREY, ls=':', marker=None, label='Oracle, no selection'),
}
MAIN_POWER = ['SIGLE-sel', 'SIGLE-sat', 'SIGLE-sel-1', 'SIGLE-sel-max', 'Score-1', 'TT-1', 'TT-Bonferroni',
              'Split-1/2', 'NP-oracle', 'Oracle-unconditional']
MAIN_CDF = ['SIGLE-sel', 'SIGLE-sat', 'SIGLE-sel-1', 'Score-1', 'TT-1', 'TT-Bonferroni', 'Intercept']
NULL_CDF = ['SIGLE-sel', 'SIGLE-sat', 'SIGLE-sel-1', 'Score-1', 'TT-1', 'TT-Bonferroni', 'Naive']

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'lines.linewidth': 1.8, 'lines.markersize': 5})


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(out, name + '.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def load_group(res, group):
    out = []
    for f in sorted(glob.glob(os.path.join(res, group, '*.pkl'))):
        with open(f, 'rb') as fh:
            out.append(pickle.load(fh))
    return out


def by_alternative(jobs):
    """{alternative name (job name without _repXXX): [jobs]}"""
    d = defaultdict(list)
    for j in jobs:
        d[j['cfg']['name'].rsplit('_rep', 1)[0]].append(j)
    return d


def nu_of(name):
    return float(name.split('_')[1])


# ---------------------------------------------------------------------------------------------------
# Aggregation over replicates of Y^obs
# ---------------------------------------------------------------------------------------------------
def power_over_reps(jobs, method):
    """Mean over replicates of the conditional power (0 when no test is performed), and its s.e."""
    vals = np.array([j['power'][method][ALPHA_IDX] if (j['testable'] and method in j.get('power', {})) else 0.0
                     for j in jobs])
    return vals.mean(), vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0


def pooled_cdf(jobs, method, grid):
    """CDF of the p-value given that a test is performed: each testable replicate contributes the
    p-values of its conditional draws with total weight 1/(#testable replicates)."""
    cdfs = []
    for j in jobs:
        if j['testable'] and method in j.get('pvals_alt', {}):
            pv = np.sort(np.asarray(j['pvals_alt'][method]))
            cdfs.append(np.searchsorted(pv, grid, side='right') / len(pv))
    return np.mean(cdfs, axis=0) if cdfs else None


def plot_cdfs(ax, jobs, methods, title):
    grid = np.linspace(0, 1, 401)
    for m in methods:
        c = pooled_cdf(jobs, m, grid)
        if c is None:
            continue
        st = STYLE[m]
        ax.step(grid, c, where='post', color=st['color'], ls=st['ls'], label=st['label'])
    ax.plot([0, 1], [0, 1], color='#bdbdbd', lw=1, ls='-', zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel('p-value')
    ax.set_ylabel('CDF')
    ax.set_title(title, fontsize=11)


def legend_below(fig, axes, ncol=3):
    h, l = [], []
    for ax in np.atleast_1d(axes):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=ncol, fontsize=9.5)


# ---------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------
def fig_intro(res, out):
    groups = by_alternative(load_group(res, 'fig1'))
    if not groups:
        return print("[skip] fig1")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, (key, title) in zip(axes, [('null', r'(a) $\vartheta^\star=0$'),
                                       ('dis_0.2', r'(b) $\vartheta^\star=0.2\times\mathbf{1}_d$')]):
        if key in groups:
            plot_cdfs(ax, groups[key], ['Score-1', 'TT-1', 'SIGLE-sel', 'SIGLE-sat'], title)
    legend_below(fig, axes, ncol=4)
    save(fig, out, 'fig1_intro')


def fig_setting1_null(res, out):
    jobs = load_group(res, 's1_null')
    if not jobs:
        return print("[skip] s1_null")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    plot_cdfs(axes[0], jobs, NULL_CDF, '(a) conditional p-values, global null')
    # (b) one p-value per data set: p(Y^obs) over the replicates
    grid = np.linspace(0, 1, 401)
    for m in NULL_CDF:
        pv = np.sort([j['pval_obs'][m] for j in jobs if j['testable']])
        st = STYLE[m]
        axes[1].step(grid, np.searchsorted(pv, grid, side='right') / max(len(pv), 1), where='post',
                     color=st['color'], ls=st['ls'], label=st['label'])
    axes[1].plot([0, 1], [0, 1], color='#bdbdbd', lw=1, zorder=0)
    axes[1].set_title(r'(b) $p(Y^{\rm obs})$ over %d replicates' % sum(j['testable'] for j in jobs), fontsize=11)
    axes[1].set_xlabel('p-value')
    legend_below(fig, axes, ncol=4)
    save(fig, out, 'setting1_null_calibration')


def fig_power_curves(res, out, split_jobs):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (group, fam, title) in zip(axes, [('s1_loc', 'loc', r'(a) localized $\vartheta^\star=\nu e_1$'),
                                              ('s1_dis', 'dis', r'(b) disseminated $\vartheta^\star=\nu\mathbf{1}_d$')]):
        groups = by_alternative(load_group(res, group))
        null = load_group(res, 's1_null')
        if not groups:
            print(f"[skip] {group}")
            continue
        nus = sorted(nu_of(k) for k in groups)
        series = {}
        for m in MAIN_POWER:
            if m in ('Split-1/2', 'Oracle-unconditional'):
                continue
            pts = [(0.0, *power_over_reps(null, m))] if null and m != 'NP-oracle' else []
            pts += [(nu_of(k), *power_over_reps(v, m)) for k, v in groups.items()]
            pts.sort()
            series[m] = np.array(pts)
        sp = split_jobs.get(fam)
        if sp is not None:
            for m in ('Split-1/2', 'Oracle-unconditional'):
                series[m] = np.array([(nu, r[m][ALPHA_IDX], 0.0) for nu, r in sorted(sp['results'].items())
                                      if nu <= max(nus) + 1e-9])
        for m, arr in series.items():
            st = STYLE[m]
            ax.errorbar(arr[:, 0], arr[:, 1], yerr=1.96 * arr[:, 2], color=st['color'], ls=st['ls'],
                        marker=st['marker'], label=st['label'], capsize=0, elinewidth=0.8,
                        lw=1.0 if m in ('NP-oracle', 'Oracle-unconditional') else 1.8)
            for x, y, se in arr:
                rows.append(dict(family=fam, nu=x, method=m, power_5pct=y, se=se))
        ax.axhline(0.05, color='#bdbdbd', lw=1, zorder=0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(r'$\nu$')
        ax.set_ylabel('power at level 5%')
        ax.set_title(title, fontsize=11)
    legend_below(fig, axes, ncol=4)
    save(fig, out, 'setting1_power_curves')
    write_csv(os.path.join(out, 'setting1_power.csv'), rows)


def fig_setting1_cdfs(res, out):
    for group, keys, name in [('s1_loc', ['loc_0.7', 'loc_1.0'], 'setting1_cdf_localized'),
                              ('s1_dis', ['dis_0.2', 'dis_0.3'], 'setting1_cdf_disseminated')]:
        groups = by_alternative(load_group(res, group))
        keys = [k for k in keys if k in groups]
        if not keys:
            print(f"[skip] {name}")
            continue
        fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 3.8), squeeze=False)
        for ax, k in zip(axes[0], keys):
            plot_cdfs(ax, groups[k], MAIN_CDF + ['NP-oracle'], k.replace('_', r' $\nu=$') + '$')
        legend_below(fig, axes[0], ncol=4)
        save(fig, out, name)


def fig_setting2(res, out):
    jobs = load_group(res, 's2_exact')
    if not jobs:
        return print("[skip] s2_exact")
    r = jobs[0]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, fam, title in [(axes[0], 'loc', r'(a) localized $\nu e_1$ (exact)'),
                           (axes[1], 'dis', r'(b) disseminated $\nu\mathbf{1}_d$ (exact)')]:
        res_f = r['results'][fam]
        nus = sorted(res_f)
        for m in ['SIGLE-sel', 'SIGLE-sat', 'SIGLE-sel-1', 'SIGLE-sel-max', 'Score-1', 'TT-1', 'TT-Bonferroni',
                  'NP-oracle', 'Naive']:
            y = [res_f[nu]['power'][m][ALPHA_IDX] for nu in nus]
            st = STYLE[m]
            ax.plot(nus, y, color=st['color'], ls=st['ls'], marker=st['marker'], label=st['label'],
                    lw=1.0 if m == 'NP-oracle' else 1.8)
            rows += [dict(family=fam, nu=nu, method=m, power_5pct=v) for nu, v in zip(nus, y)]
        ax.plot(nus, [res_f[nu]['P_testable'] - res_f[nu]['P_small_EM'] for nu in nus], color='black', lw=1,
                ls=(0, (1, 2)), label=r'P($|E_M|\geq 40$): max. power of an even statistic')
        ax.axhline(0.05, color='#bdbdbd', lw=1, zorder=0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(r'$\nu$')
        ax.set_ylabel('P(test performed and rejects), level 5%')
        ax.set_title(title, fontsize=11)
    # (c) exact CDF under the null
    nu0 = sorted(r['results']['loc'])[0]
    for m in NULL_CDF:
        st = STYLE[m]
        axes[2].step(r['grid'], r['results']['loc'][nu0]['cdf'][m], where='post', color=st['color'], ls=st['ls'])
    axes[2].plot([0, 1], [0, 1], color='#bdbdbd', lw=1, zorder=0)
    axes[2].set_title('(c) exact CDF of p-values, global null', fontsize=11)
    axes[2].set_xlabel('p-value')
    legend_below(fig, axes[:2], ncol=4)
    save(fig, out, 'setting2_exact')
    write_csv(os.path.join(out, 'setting2_exact_power.csv'), rows)
    ng = r['nonglobal']
    write_csv(os.path.join(out, 'setting2_nonglobal_null_level.csv'),
              [dict(method=k, level_5pct=v, nu0=ng['nu0'], P_test_performed=ng['P_test_performed'])
               for k, v in ng['level_5pct'].items()])
    q = [dict(family=f, nu=nu, P_testable=v['P_testable'], P_EM_lt_40=v['P_small_EM'],
              **{f'EM_size_q{p}': x for p, x in zip([10, 25, 50, 75, 90], v['EM_size_quantiles'])})
         for f in r['results'] for nu, v in sorted(r['results'][f].items())]
    write_csv(os.path.join(out, 'setting2_selection_event_sizes.csv'), q)


def table_nonglobal(res, out):
    jobs = load_group(res, 's1_nonglobal')
    if not jobs:
        return print("[skip] s1_nonglobal")
    ok = [j for j in jobs if j['testable']]
    rows = [dict(method=m, conditional_level_5pct=np.mean([j['power'][m][ALPHA_IDX] for j in ok]),
                 level_of_pobs_5pct=np.mean([j['pval_obs'][m] <= 0.05 for j in ok]), n_reps_tested=len(ok),
                 n_reps=len(jobs)) for m in ok[0]['power']] if ok else []
    write_csv(os.path.join(out, 'setting1_nonglobal_null_level.csv'), rows)
    if ok:
        fig, ax = plt.subplots(figsize=(5, 4))
        plot_cdfs(ax, ok, NULL_CDF, r'Non-global null $\theta_0=0.5\,e_1$ (Setting 1)')
        ax.legend(fontsize=8.5)
        save(fig, out, 'setting1_nonglobal_null')


def fig_app_clt(res, out):
    groups = by_alternative(load_group(res, 'app_clt'))
    if not groups:
        return print("[skip] app_clt")
    keys = sorted(groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 3.8), squeeze=False)
    for ax, k in zip(axes[0], keys):
        plot_cdfs(ax, groups[k], ['SIGLE-sel-chi2', 'SIGLE-sat-chi2', 'SIGLE-sel', 'SIGLE-sat'],
                  r'$\lambda=%s$' % k.split('lam')[1])
        # distinguish sampled calibration (thin) from chi2 calibration (thick)
        for line in ax.get_lines()[2:4]:
            line.set_color(GREEN)
    axes[0][0].legend(['SIGLE sel., $\\chi^2$', 'SIGLE sat., $\\chi^2$', 'SIGLE sel., sampled', 'SIGLE sat., sampled'],
                      fontsize=9)
    save(fig, out, 'appendix_clt_calibration')


def fig_app_statistics(res, out):
    groups = by_alternative(load_group(res, 's1_dis'))
    if 'dis_0.2' not in groups:
        return print("[skip] appendix statistics")
    jobs = groups['dis_0.2']
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    plot_cdfs(axes[0, 0], jobs, ['SIGLE-sat', 'SIGLE-sat-full'], r'(a) saturated, $\vartheta^\star=0.2\mathbf{1}_d$')
    plot_cdfs(axes[1, 0], jobs, ['SIGLE-sel', 'SIGLE-sel-full'], r'(c) selected, $\vartheta^\star=0.2\mathbf{1}_d$')
    axes[0, 0].legend(fontsize=9)
    axes[1, 0].legend(fontsize=9)
    j = next((j for j in jobs if j['testable'] and 'null_stats' in j), None)
    if j is not None:
        for ax, key, tag in [(axes[0, 1], 'SIGLE-sat', '(b)'), (axes[1, 1], 'SIGLE-sel', '(d)')]:
            x = np.asarray(j['null_stats'][key], dtype=float)
            x = x[np.isfinite(x)]
            qs = np.linspace(0.01, 0.99, 99)
            emp = np.quantile(x, qs)
            dfs = np.arange(1, 60)
            best = dfs[np.argmin([np.sum((scipy.stats.chi2.ppf(qs, k) - emp) ** 2) for k in dfs])]
            ax.hist(x, bins=60, density=True, color=BLUE, alpha=0.35, label='SIGLE statistic under the null')
            xx = np.linspace(0, np.quantile(x, 0.995), 300)
            ax.plot(xx, scipy.stats.chi2.pdf(xx, best), color=ORANGE, label=r'$\chi^2(%d)$ (best fit)' % best)
            ax.plot(xx, scipy.stats.chi2.pdf(xx, j['s']), color=GREY, ls='--', label=r'$\chi^2(s=%d)$ (CLT)' % j['s'])
            ax.set_title(f'{tag} null density, M = {list(j["M"])}', fontsize=11)
            ax.legend(fontsize=9)
    save(fig, out, 'appendix_statistics')


def fig_ellipse(res, out):
    jobs = {j['cfg']['name']: j for j in load_group(res, 'ellipse')}
    if not jobs:
        return print("[skip] ellipse")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3))
    for ax, key, title in [(axes[0], 'null', r'(a) $\vartheta^\star=0$, $\lambda=7$'),
                           (axes[1], 'alt', r'(b) $\vartheta^\star=0.5e_1$, $\lambda=9$')]:
        if key not in jobs:
            continue
        j = jobs[key]
        th, rej = j['theta_alt_draws'], j['reject']
        ax.scatter(*th[~rej].T, s=8, marker='+', color=GREEN, label='not rejected', lw=0.8)
        ax.scatter(*th[rej].T, s=8, marker='x', color=RED, label='rejected', lw=0.8)
        # ellipse {theta : ||V (theta - theta~)||^2 = q}
        t = np.linspace(0, 2 * np.pi, 400)
        circ = np.sqrt(j['q95']) * np.vstack([np.cos(t), np.sin(t)])
        ell = np.linalg.solve(j['V'], circ).T + j['theta_tilde']
        ax.plot(*ell.T, color=ORANGE, lw=2, label='acceptance region (5%)')
        lim = np.abs(th).max() * 1.1
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(r'$\hat\theta_1$')
        ax.set_ylabel(r'$\hat\theta_2$')
        ax.set_title(title + f'  (rejection rate {rej.mean():.2f})', fontsize=11)
    axes[0].legend(fontsize=9, loc='center')
    save(fig, out, 'ellipse')


def fig_sa(res, out):
    jobs = load_group(res, 's2_sa')
    if not jobs:
        return print("[skip] s2_sa")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = {'legacy': ORANGE, 'theory': BLUE}
    rows = []
    for j in jobs:
        cfgname = j['cfg']['name'].rsplit('_rep', 1)[0]
        tr = j['runs']['Z']['traj']
        c = colors.get(cfgname, GREY)
        axes[0].plot(tr['t'], tr['coverage'], color=c, alpha=0.6)
        axes[1].plot(tr['t'], tr['tv_unique']['alt'], color=c, alpha=0.6)
        axes[1].plot(tr['t'], tr['tv_time_avg']['alt'], color=c, alpha=0.6, ls=':')
        axes[2].plot(tr['t'], tr['frac_time_in_EM'], color=c, alpha=0.6)
        for est in ('unique', 'time_avg'):
            rows.append(dict(config=cfgname, rep=j['cfg']['rep'], EM_size=j['EM_size'], estimator=est,
                             p_exact=j['pvalues']['exact']['SIGLE-sel'], p_SA=j['pvalues'][est]['SIGLE-sel'],
                             abs_error=abs(j['pvalues'][est]['SIGLE-sel'] - j['pvalues']['exact']['SIGLE-sel']),
                             final_coverage=tr['coverage'][-1], final_TV=tr[f'tv_{est}']['alt'][-1],
                             n_lasso_fits=j['runs']['Z']['n_fits'], time=j['time']))
    for ax, ttl in zip(axes, ['(a) fraction of $E_M$ visited', '(b) TV to $\\overline{P}_{\\pi}$ (non-uniform $\\pi$)\nsolid: visited states reweighted; dotted: time average',
                              '(c) fraction of iterations spent in $E_M$']):
        ax.set_xscale('log')
        ax.set_xlabel('iteration t')
        ax.set_title(ttl, fontsize=10)
    from matplotlib.lines import Line2D
    axes[0].legend([Line2D([], [], color=ORANGE), Line2D([], [], color=BLUE)],
                   [r'legacy: $K_0=0.2$, $p_t=e^{-t/T}$', r'theory: $K_0=3$, $p=0.5$'], fontsize=9)
    save(fig, out, 'setting2_seislr_diagnostics')
    write_csv(os.path.join(out, 'setting2_seislr_pvalue_error.csv'), rows)


def fig_clt_dn(res, out):
    jobs = load_group(res, 'clt_dn')
    if not jobs:
        return print("[skip] clt_dn")
    rows = jobs[0]['rows']
    fig, ax = plt.subplots(figsize=(5.5, 4))
    N = np.array([r['N'] for r in rows])
    ax.scatter(N, [r['DN_over_sqrtN'] for r in rows], color=BLUE, s=14, label=r'$D_N/\sqrt{N}$ (exact)')
    ax.scatter(N + 0.15, [min(r['bound_i'], r['bound_ii']) / np.sqrt(r['N']) for r in rows], color=ORANGE, s=14,
               marker='x', label=r'Lemma D.3 bound $/\sqrt{N}$')
    ax.set_yscale('log')
    ax.set_xlabel('N')
    ax.set_title('Condition (1): selection events with mass $\\geq$ 1%', fontsize=10)
    ax.legend(fontsize=9)
    save(fig, out, 'appendix_condition1_DN')
    write_csv(os.path.join(out, 'appendix_condition1_DN.csv'),
              [{k: (list(v) if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows])
    viol = [r for r in rows if r['DN'] > min(r['bound_i'], r['bound_ii']) + 1e-9]
    print(f"Lemma D.3 check: {len(viol)} violations out of {len(rows)} events")


def table_runtime(res, out):
    rows = []
    for g in sorted(os.listdir(res)):
        for j in load_group(res, g):
            if 'time' in j:
                rows.append(dict(group=g, name=j['cfg']['name'], time_s=j['time'],
                                 accept_null=j.get('accept_null'), n_cal=j.get('n_cal'), n_alt=j.get('n_alt'),
                                 testable=j.get('testable')))
    write_csv(os.path.join(out, 'runtimes.csv'), rows)


def write_csv(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()})
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default='results')
    ap.add_argument('--out', default='figures')
    a = ap.parse_args()
    split = {j['cfg']['family']: j for j in load_group(a.res, 's1_split')}
    fig_intro(a.res, a.out)
    fig_setting1_null(a.res, a.out)
    fig_power_curves(a.res, a.out, split)
    fig_setting1_cdfs(a.res, a.out)
    table_nonglobal(a.res, a.out)
    fig_setting2(a.res, a.out)
    fig_app_clt(a.res, a.out)
    fig_app_statistics(a.res, a.out)
    fig_ellipse(a.res, a.out)
    fig_sa(a.res, a.out)
    fig_clt_dn(a.res, a.out)
    table_runtime(a.res, a.out)
