"""All the numerical experiments of the SIGLE paper.

Each experiment is a small independent *job* (one design, one alternative, one replicate of Y^obs),
so the whole thing runs as a SLURM job array. Results are pickled in <out>/<group>/<name>.pkl and the
figures are produced afterwards by make_paper_figures.py.

    python run_paper_experiments.py --list                      # list jobs (index, group, name)
    python run_paper_experiments.py --n_expes                   # number of jobs (for the SLURM array)
    python run_paper_experiments.py --expe_idx 17               # run job 17
    python run_paper_experiments.py --group s1_loc              # run a whole group sequentially
    python run_paper_experiments.py --all --quick               # small smoke test of every job

Groups (paper item they feed):
    fig1          Figure 1 (N=200, d=10, lambda=1.5), global null and alternative 0.2*1_d
    s1_null       Setting 1 calibration under the global null (Fig. 'cali-null' (a))
    s1_loc        Setting 1, localized alternatives nu*e_1, power curves and CDFs
    s1_dis        Setting 1, disseminated alternatives nu*1_d
    s1_split      Setting 1, data splitting and oracle (no selection) baselines, all nu
    s1_nonglobal  Setting 1, NON-global simple null theta0 = nu0 e_1 (importance of conditioning on a true
                  non-uniform null; calibration check)
    app_clt       Appendix D.4: CLT (chi2) calibration for lambda in {0.1, 0.5}
    ellipse       Figure 'ellipse' (N=100, d=5, |M|=2)
    s2_enum       Setting 2 (N=20, d=15, lambda=3): lasso on the whole hypercube (run FIRST)
    s2_exact      Setting 2: exact level / power / CDFs of all methods (needs s2_enum)
    s2_sa         Setting 2: SEI-SLR diagnostics against the exact conditional law (needs s2_enum)
    clt_dn        Appendix D.3: exact D_N of condition (1) and Lemma D.3 bounds for small N
"""
import argparse
import os
import pickle
import time
import warnings
import zlib

import numpy as np
import scipy.stats

warnings.filterwarnings("ignore")

import PSILOGIT
from PSILOGIT.tools import *
from PSILOGIT.Methods.Battery import ALL_METHODS

ALPHAS = np.array([0.01, 0.05, 0.1])
DESIGN_SEED = 0            # one fixed design per setting (fixed-design inference)
MAX_SAVED_PVALUES = 5000   # p-values of conditional alternative draws kept per job (power uses all)

# ---------------------------------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------------------------------
SETTINGS = {
    'fig1': dict(N=200, d=10, lam=1.5),
    's1': dict(N=100, d=10, lam=5.0),
    's2': dict(N=20, d=15, lam=1.5),
    'ellipse_null': dict(N=100, d=5, lam=7.0),
    'ellipse_alt': dict(N=100, d=5, lam=9.0),
}
QUICK_S2 = dict(N=12, d=8, lam=1.5)   # used by --quick so that the enumeration takes seconds


def loc(nu, d):
    return [nu] + [0.0] * (d - 1)


def dis(nu, d):
    return [nu] * d


def build_expes(reps=20, T_null=1_000_000, T_alt=1_000_000, T_sa=500_000, target_null=5000, target_alt=2000):
    E = []

    def rs(group, name, setting, theta_alt, rep, null='global', lam=None, methods=None, Tn=T_null, Ta=T_alt):
        cfg = dict(SETTINGS[setting])
        if lam is not None:
            cfg['lam'] = lam
        E.append(dict(type='rs', group=group, name=f"{name}_rep{rep:03d}", setting=setting, **cfg,
                      theta_alt=list(theta_alt), rep=rep, null=null, T_null=Tn, T_alt=Ta, target_null=target_null,
                      target_alt=target_alt, methods=methods))

    d = 10
    if True:
        for r in range(reps):
            rs('fig1', 'null', 'fig1', [0.0] * d, r)
            rs('fig1', 'dis_0.2', 'fig1', dis(0.2, d), r)
            rs('s1_null', 'null', 's1', [0.0] * d, r)
            for nu in np.round(np.arange(0.1, 1.01, 0.1), 3):
                rs('s1_loc', f'loc_{nu}', 's1', loc(nu, d), r)
            for nu in np.round(np.arange(0.025, 0.301, 0.025), 3):
                rs('s1_dis', f'dis_{nu}', 's1', dis(nu, d), r)
            rs('s1_nonglobal', 'loc_0.5_null', 's1', loc(0.5, d), r, null='selected_true')
            for lam in [0.1, 0.5]:
                rs('app_clt', f'null_lam{lam}', 's1', [0.0] * d, r, lam=lam)
        E.append(dict(type='split', group='s1_split', name='loc', setting='s1', **SETTINGS['s1'], family='loc',
                    nus=list(np.round(np.arange(0.0, 1.01, 0.1), 3)), reps=2000))
        E.append(dict(type='split', group='s1_split', name='dis', setting='s1', **SETTINGS['s1'], family='dis',
                    nus=list(np.round(np.arange(0.0, 0.301, 0.025), 3)), reps=2000))
        E.append(dict(type='ellipse', group='ellipse', name='null', setting='ellipse_null', **SETTINGS['ellipse_null'],
                    theta_alt=[0.0] * 5, T_null=T_null, T_alt=T_alt, target_null=20000, target_alt=20000))
        E.append(dict(type='ellipse', group='ellipse', name='alt', setting='ellipse_alt', **SETTINGS['ellipse_alt'],
                    theta_alt=[0.5, 0, 0, 0, 0], T_null=T_null, T_alt=T_alt, target_null=20000, target_alt=20000))
    
        for cfg_name, K0, p_fixed in [('legacy', 0.2, None), ('theory', 3.0, 0.5)]:
            for r in range(5):
                E.append(dict(type='sa_vs_exact', group='s2_sa_vs_exact', name=f'{cfg_name}_rep{r}', setting='s2', **SETTINGS['s2'],
                            K0=K0, p_fixed=p_fixed, T=T_sa, rep=r, alt_check=loc(1.0, 15)))
        E.append(dict(type='clt_dn', group='clt_dn', name='dn', Ns=[8, 10, 12, 14, 16, 18], d=5, lam_scale=0.4,
                    min_mass=0.01))
                    

    E.append(dict(type='enum', group='s2_enum', name='enum', setting='s2', **SETTINGS['s2']))
    E.append(dict(type='exact', group='s2_exact', name='exact', setting='s2', **SETTINGS['s2'],
                loc_nus=list(np.round(np.arange(0.0, 2.01, 0.1), 3)),
                dis_nus=list(np.round(np.arange(0.0, 1.61, 0.1), 3)), nonglobal_nu0=0))

    # SEI-SLR counterpart of the Setting 1 power jobs, in Setting 2 (N=20)
    for r in range(1):
        for nu in np.round(np.arange(0.0, 2.01, 0.1), 3):
            E.append(dict(type='sa', group='s2_sa_loc', name=f'loc_{nu}_rep{r:03d}', setting='s2',
                        **SETTINGS['s2'], theta_alt=loc(nu, 15), rep=r, null='global', T_sa=T_sa, K0=3,
                        p_fixed=0.5, estimator='unique', n_alt=5000, exact_coverage=False, methods=None))
        for nu in np.round(np.arange(0.0, 1.61, 0.1), 3):
            E.append(dict(type='sa', group='s2_sa_dis', name=f'dis_{nu}_rep{r:03d}', setting='s2',
                        **SETTINGS['s2'], theta_alt=dis(nu, 15), rep=r, null='global', T_sa=T_sa, K0=3,
                        p_fixed=0.5, estimator='unique', n_alt=5000, exact_coverage=False, methods=None))


    return E


def quickify(e):
    """Tiny version of a job for smoke tests."""
    e = dict(e)
    if e['type'] in ('rs', 'ellipse'):
        e['T_null'], e['T_alt'] = 200_000, 200_000
        e['target_null'], e['target_alt'] = 300, 200
    if e['type'] == 'split':
        e['reps'] = 50
    if e['type'] == 'sa':
        e['T_sa'], e['n_alt'] = 4000, 500
        e['theta_alt'] = (loc(e['theta_alt'][0], QUICK_S2['d']) if not any(e['theta_alt'][1:])
                          else dis(e['theta_alt'][0], QUICK_S2['d']))
    if e['type'] in ('enum', 'exact', 'sa_vs_exact'):
        e.update(QUICK_S2)
        if e['type'] == 'sa_vs_exact':
            e['T'] = 3000
            e['alt_check'] = loc(1.0, QUICK_S2['d'])
    if e['type'] == 'clt_dn':
        e['Ns'] = [8, 10]
    return e


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------
def rejection_rates(pvals, w=None):
    pvals = np.asarray(pvals)
    if w is None:
        return np.array([(pvals <= a).mean() for a in ALPHAS])
    return np.array([w @ (pvals <= a) for a in ALPHAS])


def methods_for(e, null_run):
    if e.get('methods'):
        return e['methods']
    ms = list(ALL_METHODS)
    if null_run:
        ms.remove('NP-oracle')
    return ms


def make_model(e, rep_seed):
    return PSILOGIT.PSILOGIT(truetheta=np.asarray(e['theta_alt'], dtype=float), regularization=e['lam'],
                             n=e['N'], p=e['d'], design_seed=DESIGN_SEED, data_seed=rep_seed)


# ---------------------------------------------------------------------------------------------------
# Job: rejection sampling (Settings 1, Fig. 1, appendices)
# ---------------------------------------------------------------------------------------------------
def job_rs(e, n_jobs):
    t0 = time.time()
    alt = np.asarray(e['theta_alt'], dtype=float)
    m = make_model(e, rep_seed=10_000 + e['rep'])
    M = m.M
    out = dict(cfg=e, M=M, yobs=m.yobs, testable=m.is_testable(), signal_in_M=bool(np.any(np.isin(np.flatnonzero(alt), M))))
    if not out['testable']:
        out['reason'] = 'empty M or X_M rank deficient'
        out['time'] = time.time() - t0
        return out
    s = len(M)
    if e['null'] == 'global':
        theta0, vt0 = np.zeros(s), np.zeros(e['d'])
    else:  # 'selected_true': null theta0 = alt restricted to M, a TRUE null iff supp(alt) is in M
        if not set(np.flatnonzero(alt)) <= set(M.tolist()):
            out['testable'] = False
            out['reason'] = 'selected model does not hold (support of the truth not in M)'
            out['time'] = time.time() - t0
            return out
        theta0, vt0 = alt[M], alt.copy()
    pi0 = sigmoid(m.X @ vt0)
    null_run = np.allclose(alt, vt0)
    ss = np.random.SeedSequence([e['rep'], zlib.crc32(e['name'].encode())])
    sZ, sY, sA = ss.spawn(3)
    # Z-sequence (pi~), Y-sequence (calibration): two independent runs of rejection sampling under the null
    Z, nZ = m.SEI_by_sampling(pi0, nb_ite=e['T_null'], seed=sZ, n_jobs=n_jobs, return_n_proposals=True,
                              target_accept=e['target_null'])
    Ycal = m.SEI_by_sampling(pi0, nb_ite=e['T_null'], seed=sY, n_jobs=n_jobs, target_accept=e['target_null'])
    # draws from P_alt(.|E_M): conditional power. Y^obs itself is one of them (row 0).
    Yalt, thAlt, nA = m.SEI_by_sampling(m.sig, nb_ite=e['T_alt'], seed=sA, n_jobs=n_jobs, return_thetas=True,
                                        return_n_proposals=True, target_accept=e['target_alt'])
    Yalt = np.vstack([m.yobs[None, :], Yalt])
    thAlt = np.vstack([m.theta_obs[None, :], thAlt])
    t_samp = time.time() - t0
    methods = methods_for(e, null_run)
    res, setup = m.battery_pvalues(Yalt, Z, None, Y_cal=Ycal, w_cal=None, cal_include_obs=True, theta0=theta0,
                                   alt_direction=None if null_run else alt - vt0, thetas_obs=thAlt,
                                   methods=methods, jpos=0, return_setup=True)
    keep = np.arange(min(len(Yalt), MAX_SAVED_PVALUES))
    out.update(
        s=s, accept_null=len(Z) / nZ, n_Z=len(Z), n_cal=len(Ycal), n_alt=len(Yalt) - 1, accept_alt=(len(Yalt) - 1) / nA,
        methods=methods,
        pval_obs={k: float(v[0]) for k, v in res.items()},
        power={k: rejection_rates(v) for k, v in res.items()},          # conditional power given E_M
        pvals_alt={k: np.asarray(v)[keep].astype(np.float32) for k, v in res.items()},
        pi_tilde=None if setup is None else setup['pi'], theta_tilde=None if setup is None else setup['theta'],
        time_sampling=t_samp, time=time.time() - t0)
    if setup is not None:   # null statistics (chi2 comparison of Appendix C)
        st = m.battery_statistics(Ycal[:MAX_SAVED_PVALUES], setup, ['SIGLE-sel', 'SIGLE-sat'])
        out['null_stats'] = {k: v.astype(np.float32) for k, v in st.items()}
    return out


# ---------------------------------------------------------------------------------------------------
# Job: data splitting + oracle unconditional tests (no conditioning)
# ---------------------------------------------------------------------------------------------------
def score_test_pvalue(X, y, pi0):
    U = X.T @ (y - pi0)
    I = X.T @ ((pi0 * (1 - pi0))[:, None] * X)
    return scipy.stats.chi2.sf(U @ np.linalg.solve(I, U), X.shape[1])


def job_split(e, n_jobs):
    t0 = time.time()
    rng = np.random.default_rng(12345)
    X = np.random.default_rng(DESIGN_SEED).standard_normal((e['N'], e['d']))
    N, d = X.shape
    out = dict(cfg=e, nus=e['nus'], results={})
    for nu in e['nus']:
        theta = np.asarray(loc(nu, d) if e['family'] == 'loc' else dis(nu, d))
        sig = sigmoid(X @ theta)
        supp = np.flatnonzero(theta) if nu > 0 else np.arange(d)
        rej = {k: np.zeros((e['reps'], len(ALPHAS))) for k in ['Split-1/2', 'Oracle-unconditional']}
        for r in range(e['reps']):
            y = (rng.random(N) < sig).astype(float)
            # data splitting: select on half A with lambda * |A|/N, test on half B (unconditional chi2)
            perm = rng.permutation(N)
            A, B = perm[:N // 2], perm[N // 2:]
            th = fit_l1_logistic(X[A], y[A], e['lam'] * len(A) / N)
            if th is not None:
                MA, _, _ = selection_from_theta(X[A], y[A], e['lam'] * len(A) / N, th)
                if len(MA) > 0 and np.linalg.matrix_rank(X[np.ix_(B, MA)]) == len(MA):
                    p = score_test_pvalue(X[np.ix_(B, MA)], y[B], np.full(len(B), 0.5))
                    rej['Split-1/2'][r] = p <= ALPHAS
            # oracle: no selection, true support known, full data
            p = score_test_pvalue(X[:, supp], y, np.full(N, 0.5))
            rej['Oracle-unconditional'][r] = p <= ALPHAS
        out['results'][nu] = {k: v.mean(0) for k, v in rej.items()}
    out['time'] = time.time() - t0
    return out


# ---------------------------------------------------------------------------------------------------
# Job: ellipse figure (|M| = 2)
# ---------------------------------------------------------------------------------------------------
def job_ellipse(e, n_jobs):
    t0 = time.time()
    alt = np.asarray(e['theta_alt'], dtype=float)
    for seed in range(10_000):
        m = make_model(e, rep_seed=seed)
        if len(m.M) == 2 and m.is_testable() and (np.all(alt == 0) or 0 in m.M):
            break
    ss = np.random.SeedSequence(seed)
    sZ, sY, sA = ss.spawn(3)
    pi0 = np.full(e['N'], 0.5)
    Z = m.SEI_by_sampling(pi0, nb_ite=e['T_null'], seed=sZ, n_jobs=n_jobs, target_accept=e['target_null'])
    Ycal = m.SEI_by_sampling(pi0, nb_ite=e['T_null'], seed=sY, n_jobs=n_jobs, target_accept=e['target_null'])
    Yalt = m.SEI_by_sampling(m.sig, nb_ite=e['T_alt'], seed=sA, n_jobs=n_jobs, target_accept=e['target_alt'])
    res, setup = m.battery_pvalues(Yalt, Z, None, Y_cal=Ycal, cal_include_obs=True, methods=['SIGLE-sel'],
                                   return_setup=True)
    stat_cal = m.battery_statistics(Ycal, setup, ['SIGLE-sel'])['SIGLE-sel']
    XM = m.X[:, m.M]
    th_alt = 0.5 * (mle_newton(XM, Yalt) - mle_newton(XM, 1 - Yalt))
    return dict(cfg=e, data_seed=seed, M=m.M, theta_tilde=setup['theta'], V=setup['V'],
                q95=np.quantile(stat_cal, 0.95), theta_alt_draws=th_alt[:MAX_SAVED_PVALUES],
                reject=(res['SIGLE-sel'] <= 0.05)[:MAX_SAVED_PVALUES], n_cal=len(Ycal), time=time.time() - t0)


# ---------------------------------------------------------------------------------------------------
# Setting 2: exhaustive enumeration and exact analysis
# ---------------------------------------------------------------------------------------------------
def enum_path(out_dir, e):
    return os.path.join(out_dir, 's2_enum', f"enum_N{e['N']}_d{e['d']}_lam{e['lam']}.npz")


def job_enum(e, n_jobs, out_dir):
    t0 = time.time()
    m = PSILOGIT.PSILOGIT(truetheta=np.zeros(e['d']), regularization=e['lam'], n=e['N'], p=e['d'],
                          design_seed=DESIGN_SEED, data_seed=0)
    codes, thetas = m.enumerate_hypercube(n_jobs=n_jobs)
    path = enum_path(out_dir, e)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, codes=codes, thetas=thetas, X=m.X, lam=e['lam'])
    return dict(cfg=e, path=path, time=time.time() - t0)


def load_enum(e, n_jobs, out_dir):
    path = enum_path(out_dir, e)
    if not os.path.exists(path):
        print("Enumeration not found: computing it now.")
        job_enum(e, n_jobs, out_dir)
    z = np.load(path)
    m = PSILOGIT.PSILOGIT(truetheta=np.zeros(e['d']), regularization=e['lam'], X=z['X'], yobs=np.zeros(e['N']),
                          M=np.array([0]))
    return m, z['codes'], z['thetas'].astype(float)


def groups_of(codes, d):
    """
    Codes[k] is the bitmask of M̂(y) for each of the 2^N responses.
    Sorts the indices by code and cuts where the code changes, so each group is exactly one selection event.
    """
    order = np.argsort(codes, kind='stable')
    sc = codes[order]
    cuts = np.flatnonzero(np.diff(sc)) + 1
    for g in np.split(order, cuts):
        c = codes[g[0]]
        if c > 0:
            yield c, np.array([k for k in range(d) if (c >> k) & 1]), g


def job_exact(e, n_jobs, out_dir):
    """Exact (no Monte Carlo) level, power and p-value CDFs in Setting 2.

    For every selection event E_M (M = M_hat(y) for some y), all the tests are calibrated with the exact
    conditional null law (uniform on E_M at the global null). The exact rejection probability under
    P_vartheta is then sum_y P_vartheta(y) 1{p(y) <= alpha}, the y with an untestable M counting as
    non-rejections.
    """
    t0 = time.time()
    m, codes, thetas = load_enum(e, n_jobs, out_dir)
    N, d = m.X.shape
    K = 1 << N
    Yall = states_from_integers(np.arange(K), N).astype(np.float32)
    families = {'loc': (np.eye(d)[0], e['loc_nus']), 'dis': (np.ones(d), e['dis_nus'])}
    base_methods = [k for k in ALL_METHODS if k != 'NP-oracle']
    P = {k: np.ones(K, dtype=np.float32) for k in base_methods + ['NP-oracle-loc', 'NP-oracle-dis']}
    sizeEM = np.zeros(K, dtype=np.int64)
    testable = np.zeros(K, dtype=bool)
    logp_null = log_proba(Yall, np.full(N, 0.5))
    groups = list(groups_of(codes, d))
    for c, M, idx in groups:
        # idx is the set of all k with codes[k] == c, which is E_M for M = bits of c, and Y = Yall[idx] holds only those vectors.
        sizeEM[idx] = len(idx)
        m.M = M
        if not m.is_testable():
            continue
        testable[idx] = True
        Y = Yall[idx].astype(float)
        w = normalized_weights(logp_null[idx])
        res = m.battery_pvalues(Y, Y, w, Y_cal=Y, w_cal=w, methods=base_methods, thetas_obs=thetas[idx])
        for k in base_methods:
            P[k][idx] = res[k]
        for fam, (direc, _) in families.items():
            r = m.battery_pvalues(Y, Y, w, Y_cal=Y, w_cal=w, methods=['NP-oracle'], alt_direction=direc)
            P[f'NP-oracle-{fam}'][idx] = r['NP-oracle']
    out = dict(cfg=e, X=m.X, n_events=len(groups), methods=list(P), results={})
    grid = np.linspace(0, 1, 401)
    for fam, (direc, nus) in families.items():
        out['results'][fam] = {}
        for nu in nus:
            theta = nu * direc
            w = np.exp(log_proba(Yall, sigmoid(m.X @ theta)))
            r = dict(P_testable=float(w @ testable),
                     P_small_EM=float(w @ (testable & (sizeEM < 2 / 0.05))),   # |E_M| < 40: no rejection possible at 5%
                     power={}, cdf={})
            for k, pv in P.items():
                if k.startswith('NP-oracle') and not k.endswith(fam):
                    continue
                name = 'NP-oracle' if k.startswith('NP-oracle') else k
                rej = testable & (pv <= ALPHAS[:, None])
                r['power'][name] = rej.astype(float) @ w               # unconditional P(test performed & reject)
                order = np.argsort(pv[testable])
                cw = np.concatenate([[0], np.cumsum(w[testable][order])]) / max(w @ testable, 1e-300)
                r['cdf'][name] = cw[np.searchsorted(pv[testable][order], grid, side='right')]  # CDF given testable
            ws = w * testable
            r['EM_size_quantiles'] = np.interp([0.1, 0.25, 0.5, 0.75, 0.9], np.cumsum(ws[np.argsort(sizeEM)]) / ws.sum(),
                                               np.sort(sizeEM))
            out['results'][fam][nu] = r
    out['grid'] = grid
    # non-global simple null in the selected model: vartheta* = nu0 e_1, theta0 = nu0 e_pos(1) on events with 1 in M
    nu0 = e['nonglobal_nu0']
    theta = nu0 * np.eye(d)[0]
    pi_true = sigmoid(m.X @ theta)
    logp = log_proba(Yall, pi_true)
    w_true = np.exp(logp)
    rej_ng = {k: 0.0 for k in ['SIGLE-sel', 'SIGLE-sat', 'Score-1', 'TT-1', 'TT-Bonferroni', 'Naive']}
    mass = 0.0
    for c, M, idx in groups:
        if 0 not in M:
            continue
        m.M = M
        if not m.is_testable():
            continue
        Y = Yall[idx].astype(float)
        wv = normalized_weights(logp[idx])
        theta0 = nu0 * (M == 0).astype(float)
        res = m.battery_pvalues(Y, Y, wv, Y_cal=Y, w_cal=wv, theta0=theta0, methods=list(rej_ng),
                                thetas_obs=thetas[idx])
        mass += w_true[idx].sum()
        for k in rej_ng:
            rej_ng[k] += w_true[idx] @ (res[k] <= 0.05)
    out['nonglobal'] = dict(nu0=nu0, P_test_performed=mass, level_5pct={k: v / mass for k, v in rej_ng.items()})
    out['time'] = time.time() - t0
    return out

def _sa_states(m, e, seed, pi_weights):
    """One SEI-SLR run (random start, independent of Y^obs). Returns the integer codes of the visited
    states of E_M (with repetitions) and diagnostics."""
    N = m.X.shape[0]
    valid, path, _, energies = m.SEI_SLR(total_length_SEISLR_path=e['T_sa'], K0=e.get('K0', 3.0),
                                         p_fixed=e.get('p_fixed', 0.5), random_start=True, seed=seed, verbose=False)
    ks = valid.astype(np.int64) @ (1 << np.arange(N)) if len(valid) else np.zeros(0, dtype=np.int64)
    diag = dict(frac_in_EM=float(len(valid) / len(path)), n_visited_EM=int(len(np.unique(ks))),
                n_fits=int(m.last_SEI_SLR_info['n_fits']))
    return ks, diag


def _weighted_states(ks, estimator, N, pi):
    "States used by the estimators and their normalised importance weights P_pi(y) (x visits if time_avg)."
    if len(ks) == 0:
        return np.zeros((0, N)), np.zeros(0), np.zeros(0, dtype=np.int64)
    keys = ks if estimator == 'time_avg' else np.unique(ks)
    Y = states_from_integers(keys, N).astype(float)
    return Y, normalized_weights(log_proba(Y, pi)), keys


def job_sa(e, n_jobs, out_dir=None):
    """Same output as job_rs, but the conditional laws are sampled with SEI-SLR instead of rejection sampling.

    Three independent runs (random starts, independent of Y^obs) play the roles of the Z-sequence (pi~),
    the Y-sequence (calibration) and the draws from P_alt(.|E_M) (conditional power). A run does not depend
    on the parameter (it targets the uniform law on E_M); the parameter only enters through the importance
    weights P_theta(y) 1_{E_M}(y). Draws from P_alt(.|E_M) = visited states resampled with weights P_alt(y);
    row 0 is Y^obs.

    Keys of e: N, d, lam, theta_alt, rep, null ('global' | 'selected_true'), T_sa.
    Optional: K0 (3.0), p_fixed (0.5), estimator ('unique' | 'time_avg'), n_alt (5000), methods,
              exact_coverage (also enumerate {0,1}^N and report the fraction of E_M covered; N <= 22).
    """
    t0 = time.time()
    alt = np.asarray(e['theta_alt'], dtype=float)
    m = make_model(e, rep_seed=10_000 + e['rep'])
    M, N = m.M, e['N']
    out = dict(cfg=e, M=M, yobs=m.yobs, testable=m.is_testable(),
               signal_in_M=bool(np.any(np.isin(np.flatnonzero(alt), M))))
    if not out['testable']:
        out['reason'] = 'empty M or X_M rank deficient'
        out['time'] = time.time() - t0
        return out
    s = len(M)
    if e['null'] == 'global':
        theta0, vt0 = np.zeros(s), np.zeros(e['d'])
    else:
        if not set(np.flatnonzero(alt)) <= set(M.tolist()):
            out.update(testable=False, reason='selected model does not hold (support of the truth not in M)',
                       time=time.time() - t0)
            return out
        theta0, vt0 = alt[M], alt.copy()
    pi0 = sigmoid(m.X @ vt0)
    null_run = np.allclose(alt, vt0)
    est = e.get('estimator', 'unique')
    ss = np.random.SeedSequence([e['rep'], zlib.crc32(e['name'].encode())])
    sZ, sY, sA = ss.spawn(3)
    kZ, dZ = _sa_states(m, e, sZ, pi0)
    kY, dY = _sa_states(m, e, sY, pi0)
    kA, dA = _sa_states(m, e, sA, m.sig)
    Z, wZ, _ = _weighted_states(kZ, est, N, pi0)
    Ycal, wC, _ = _weighted_states(kY, est, N, pi0)
    Ua, wA, keysA = _weighted_states(kA, est, N, m.sig)
    if min(len(Z), len(Ycal), len(Ua)) == 0:       # a run never reached E_M: no valid p-value
        out.update(testable=False, reason='SEI-SLR never reached E_M', diag=dict(Z=dZ, Y=dY, A=dA),
                   time=time.time() - t0)
        return out
    rng = np.random.default_rng(sA.generate_state(1)[0])
    n_alt = e.get('n_alt', 5000)
    idx = rng.choice(len(Ua), size=n_alt, p=wA)
    uk, inv = np.unique(keysA, return_inverse=True)                  # lasso solutions (reused by the TT methods)
    th_U = batch_l1_logistic(m.X, states_from_integers(uk, N).astype(float), m.lamb)[0][inv]
    Yalt = np.vstack([m.yobs[None, :], Ua[idx]])
    thAlt = np.vstack([m.theta_obs[None, :], th_U[idx]])
    t_samp = time.time() - t0
    methods = methods_for(e, null_run)
    res, setup = m.battery_pvalues(Yalt, Z, wZ, Y_cal=Ycal, w_cal=wC, cal_include_obs=False, theta0=theta0,
                                   alt_direction=None if null_run else alt - vt0, thetas_obs=thAlt,
                                   methods=methods, jpos=0, return_setup=True)
    keep = np.arange(min(len(Yalt), MAX_SAVED_PVALUES))
    out.update(
        s=s, estimator=est, n_Z=len(Z), n_cal=len(Ycal), n_alt=n_alt, n_unique_alt=len(Ua),
        diag=dict(Z=dZ, Y=dY, A=dA), methods=methods,
        pval_obs={k: float(v[0]) for k, v in res.items()},
        power={k: rejection_rates(v[1:]) for k, v in res.items()},         # conditional power given E_M
        pvals_alt={k: np.asarray(v)[keep].astype(np.float32) for k, v in res.items()},
        pi_tilde=None if setup is None else setup['pi'], theta_tilde=None if setup is None else setup['theta'],
        time_sampling=t_samp, time=time.time() - t0)
    if e.get('exact_coverage') and out_dir is not None and N <= 22:
        _, codes, _ = load_enum(e, n_jobs, out_dir)
        EM = np.flatnonzero(codes == mask_of(M))
        out['EM_size'] = len(EM)
        out['coverage'] = {nm: float(np.isin(EM, k).mean()) for nm, k in [('Z', kZ), ('Y', kY), ('A', kA)]}
    return out

def job_sa_vs_exact(e, n_jobs, out_dir):
    """SEI-SLR against the exact conditional law of Setting 2.

    Tracks along the path: coverage of E_M, total variation between the SEI-SLR estimate of the conditional
    law and the exact one (both the time-average estimator of Prop. 4.3 and the 'visited states reweighted'
    estimator), for the global null (uniform weights) and for a non-uniform law (alt_check, which tests the
    importance reweighting), and the SIGLE p-value of Y^obs.
    """
    t0 = time.time()
    mm, codes, _ = load_enum(e, n_jobs, out_dir)
    N, d = mm.X.shape
    K = 1 << N
    # pick a Y^obs whose selection event has a moderate size (deterministic in rep)
    rng = np.random.default_rng(777 + e['rep'])
    for _ in range(100_000):
        k = int(rng.integers(1, K - 1))
        c = codes[k]
        if c > 0 and 30 <= np.sum(codes == c) <= 3000:
            break
    M = np.array([j for j in range(d) if (c >> j) & 1])
    yobs = states_from_integers([k], N)[0]
    m = PSILOGIT.PSILOGIT(truetheta=np.zeros(d), regularization=e['lam'], X=mm.X, yobs=yobs)
    assert mask_of(m.M) == c
    EM = np.flatnonzero(codes == c)
    Y_EM = states_from_integers(EM, N).astype(float)
    exact_laws = {'null': np.full(len(EM), 1 / len(EM)),
                  'alt': normalized_weights(log_proba(Y_EM, sigmoid(m.X @ np.asarray(e['alt_check']))))}
    pos = {int(k): i for i, k in enumerate(EM)}
    runs = {}
    for run_name, start in [('Z', 'random'), ('Y', 'obs')]:
        valid, path, _, energies = m.SEI_SLR(total_length_SEISLR_path=e['T'], K0=e['K0'], p_fixed=e['p_fixed'],
                                             random_start=(start == 'random'),
                                             seed=[e['rep'], 0 if run_name == 'Z' else 1], verbose=False)
        inEM = m.last_SEI_SLR_info['in_EM']
        ks = path.astype(np.int64) @ (1 << np.arange(N))
        checkpoints = np.unique(np.geomspace(100, e['T'], 30).astype(int))
        traj = {'t': checkpoints, 'coverage': [], 'frac_time_in_EM': [], 'tv_time_avg': {l: [] for l in exact_laws},
                'tv_unique': {l: [] for l in exact_laws}}
        counts = np.zeros(len(EM))
        last = 0
        for t in checkpoints:
            seg = ks[last:t][inEM[last:t]]
            for kk in seg:
                counts[pos[int(kk)]] += 1
            last = t
            visited = counts > 0
            traj['coverage'].append(visited.mean())
            traj['frac_time_in_EM'].append(inEM[:t].mean())
            for l, law in exact_laws.items():
                for est, base in [('tv_time_avg', counts), ('tv_unique', visited.astype(float))]:
                    # time average (Prop. 4.3): P_hat(y) prop. to #visits(y) * P(y); unique: 1{visited} * P(y)
                    q = base * law
                    q = q / q.sum() if q.sum() > 0 else q
                    traj[est][l].append(0.5 * np.abs(q - law).sum() if q.sum() > 0 else 1.0)
        runs[run_name] = dict(traj=traj, n_fits=m.last_SEI_SLR_info['n_fits'],
                              valid_unique=np.unique(ks[inEM]), valid_all=ks[inEM])
    # SIGLE p-value of Y^obs: exact vs SEI-SLR (two estimators)
    w_ex = exact_laws['null']
    ex = m.battery_pvalues(yobs[None], Y_EM, w_ex, Y_cal=Y_EM, w_cal=w_ex, methods=['SIGLE-sel', 'SIGLE-sat'])
    pv = {'exact': {k: float(v[0]) for k, v in ex.items()}}
    for est in ['unique', 'time_avg']:
        key = 'valid_unique' if est == 'unique' else 'valid_all'
        Zs = states_from_integers(runs['Z'][key], N).astype(float)
        Ys = states_from_integers(runs['Y'][key], N).astype(float)
        if len(Zs) == 0 or len(Ys) == 0:
            pv[est] = {'SIGLE-sel': 1.0, 'SIGLE-sat': 1.0}
            continue
        wz = normalized_weights(log_proba(Zs, np.full(N, .5)))
        wy = normalized_weights(log_proba(Ys, np.full(N, .5)))
        r = m.battery_pvalues(yobs[None], Zs, wz, Y_cal=Ys, w_cal=wy, methods=['SIGLE-sel', 'SIGLE-sat'])
        pv[est] = {k: float(v[0]) for k, v in r.items()}
    for r in runs.values():
        r.pop('valid_all')
    return dict(cfg=e, M=M, EM_size=len(EM), runs=runs, pvalues=pv, time=time.time() - t0)


# ---------------------------------------------------------------------------------------------------
# Appendix D.3: exact D_N (condition (1)) and Lemma D.3 bounds
# ---------------------------------------------------------------------------------------------------
def job_clt_dn(e, n_jobs, out_dir):
    t0 = time.time()
    rows = []
    for N in e['Ns']:
        lam = e['lam_scale'] * np.sqrt(N)
        m = PSILOGIT.PSILOGIT(truetheta=np.zeros(e['d']), regularization=lam, n=N, p=e['d'],
                              design_seed=DESIGN_SEED, data_seed=0)
        codes, _ = m.enumerate_hypercube(n_jobs=n_jobs)
        K = 1 << N
        Yall = states_from_integers(np.arange(K), N)
        for c, M, idx in groups_of(codes, e['d']):
            p = len(idx) / K
            if p < e['min_mass']:
                continue
            DN = m.exact_DN(Yall[idx], np.ones(len(idx)))
            inE = np.zeros(K, dtype=bool)
            inE[idx] = True
            Inf = [np.mean(inE[np.arange(K) | (1 << i)] != inE[np.arange(K) & ~(1 << i)]) for i in range(N)]
            rows.append(dict(N=N, lam=lam, M=M, p=p, DN=DN, DN_over_sqrtN=DN / np.sqrt(N),
                             bound_i=np.sqrt(N * (1 - p) / p), bound_ii=np.sum(Inf) / (2 * p)))
    return dict(cfg=e, rows=rows, time=time.time() - t0)


# ---------------------------------------------------------------------------------------------------
JOBS = {'rs': job_rs, 'split': job_split, 'ellipse': job_ellipse}
JOBS_WITH_DIR = {'enum': job_enum, 'exact': job_exact, 'sa_vs_exact': job_sa_vs_exact, 'clt_dn': job_clt_dn, "sa": job_sa}


def run_one(e, out_dir, n_jobs, force=False):
    path = os.path.join(out_dir, e['group'], f"{e['name']}.pkl")
    if os.path.exists(path) and not force:
        print(f"[skip] {path} exists")
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"[run] {e['group']}/{e['name']}", flush=True)
    if e['type'] in JOBS:
        res = JOBS[e['type']](e, n_jobs)
    else:
        res = JOBS_WITH_DIR[e['type']](e, n_jobs, out_dir)
    with open(path, 'wb') as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[done] {path} ({res.get('time', 0):.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expe_idx", type=int)
    ap.add_argument("--group", type=str, help="run all jobs of a group sequentially")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n_expes", action="store_true", help="print number of jobs and exit")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny sample sizes (smoke test)")
    ap.add_argument("--reps", type=int, default=20, help="replicates of Y^obs per alternative")
    ap.add_argument("--T_null", type=int, default=1_000_000, help="max RS proposals per null sequence")
    ap.add_argument("--T_alt", type=int, default=1_000_000, help="max RS proposals for conditional alternative draws")
    ap.add_argument("--target_null", type=int, default=5000, help="accepted states wanted per null sequence")
    ap.add_argument("--target_alt", type=int, default=2000, help="accepted conditional alternative draws wanted")
    ap.add_argument("--T_sa", type=int, default=1_000_000, help="SEI-SLR iterations")
    ap.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", -1)))
    ap.add_argument("--out", type=str, default="results")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    expes = build_expes(reps=(2 if args.quick else args.reps), T_null=args.T_null, T_alt=args.T_alt, T_sa=args.T_sa,
                        target_null=args.target_null, target_alt=args.target_alt)
    if args.quick:
        expes = [quickify(e) for e in expes]
        args.out = args.out + "_quick" if args.out == "results" else args.out
    if args.n_expes:
        print(len(expes))
        raise SystemExit
    if args.list:
        for i, e in enumerate(expes):
            print(i, e['group'], e['name'])
        raise SystemExit
    if args.expe_idx is not None:
        todo = [expes[args.expe_idx]]
    elif args.group:
        todo = [e for e in expes if e['group'] == args.group]
    elif args.all:
        order = ['s2_enum']   # dependencies first
        todo = [e for e in expes if e['group'] in order] + [e for e in expes if e['group'] not in order]
    else:
        ap.error("give --expe_idx, --group or --all")
    for e in todo:
        run_one(e, args.out, args.n_jobs, args.force)
