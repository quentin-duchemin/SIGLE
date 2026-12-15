"""Battery of post-selection tests sharing the same samples from the conditional null.

All the tests below (except 'Naive', '*-chi2' and the TT methods) are calibrated with the SAME samples
from P_{theta_0}( . | E_M).

Conventions
-----------
* theta0 is the null in the selected model (vector of size s = |M|); pi0 = sigma(X_M theta0) is the
  corresponding saturated null.
* `jpos` is the position in M of the coordinate tested by the one-coordinate tests (TT-1, Score-1, Wald-1). Default 0: the first selected variable, as in TT-1 of the paper.
* Two-sided statistics are written as "large values reject". The NP oracle is one-sided.
"""
import numpy as np
import scipy.stats

from ..tools import *

ALL_METHODS = [
    # SIGLE (Section 3) ------------------------------------------------------------------------
    'SIGLE-sel',        # || G~^{-1/2} H(theta~) (theta^ - theta~) ||^2   (Eq. (3.6))
    'SIGLE-sat',        # || G~^{-1/2} X_M^T (Y - pi~) ||^2                (Eq. (B.3))
    'SIGLE-sel-full',   # same with the full conditional covariance G^c (Appendix C)
    'SIGLE-sat-full',
#    'SIGLE-sel-max',    # max_j |theta^_j - theta~_j| / sd_j, sd from H^{-1} G H^{-1}
    'SIGLE-sel-chi2',   # SIGLE-sel calibrated with the chi2_s quantile (CLT, Appendix D.4)
    'SIGLE-sat-chi2',
    # Weak learners / simple statistics, same calibration ---------------------------------------
    'Score-1',          # |x_j^T (Y - pi~)|   directional score test (= NP test vs theta0 + nu e_j)
    'Wald-1',           # |theta^_j - theta~_j|   (one coordinate, comparable to TT-1)
#    'Score-max',        # max_j |x_j^T (Y - pi~)| / sqrt(G_jj)
#    'Score-unweighted', # || X_M^T (Y - pi~) ||^2
    # References -------------------------------------------------------------------------------
    'NP-oracle',        # (vartheta_alt - vartheta_0)^T X^T Y, one-sided: most powerful conditional test
    'Naive',            # unconditional score test, chi2_s, ignores selection (NOT valid)
    # Taylor & Tibshirani (2018) ------------------------------------------------------------------
    'TT-1',
    'TT-Bonferroni',
]
DEFAULT_METHODS = [m for m in ALL_METHODS]


def _inv_sqrt_psd(A, rcond=1e-10):
    evals, evecs = np.linalg.eigh((A + A.T) / 2)
    if evals.min() <= rcond * max(evals.max(), 1e-300):
        return None
    return (evecs / np.sqrt(evals)) @ evecs.T


class Battery:

    # ------------------------------------------------------------------
    def conditional_moments(self, Z, wZ=None):
        """pi~ (weighted mean) and the full weighted covariance of the Z sample."""
        Z = np.asarray(Z, dtype=float)
        if wZ is None:
            wZ = np.full(len(Z), 1.0 / max(len(Z), 1))
        wZ = np.asarray(wZ, dtype=float)
        if len(Z) == 0 or wZ.sum() <= 0:
            return None, None
        wZ = wZ / wZ.sum()
        pi = wZ @ Z
        C = Z - pi
        return pi, (C * wZ[:, None]).T @ C

    # ------------------------------------------------------------------
    def sigle_setup(self, Z, wZ=None, theta0=None, rho=1e-6):
        """Everything SIGLE needs from the Z-sequence (Algorithm 3.1, steps 2-3)."""
        XM = self.X[:, self.M]
        s = XM.shape[1]
        theta0 = np.zeros(s) if theta0 is None else np.asarray(theta0, dtype=float)
        pi, covY = self.conditional_moments(Z, wZ)
        if pi is None:
            return None
        pi_c = np.clip(pi, 1e-12, 1 - 1e-12)
        theta_t = mle_newton(XM, pi_c[None, :], rho=rho)[0]          # Psi_rho(X_M^T pi~), convex problem
        G = XM.T @ ((pi_c * (1 - pi_c))[:, None] * XM)
        Gc = XM.T @ covY @ XM
        H = XM.T @ (sigmoid1(XM @ theta_t)[:, None] * XM)
        G12, Gc12 = _inv_sqrt_psd(G), _inv_sqrt_psd(Gc)
        Hinv = np.linalg.inv(H)
        Sig = Hinv @ G @ Hinv
        pi0 = sigmoid(XM @ theta0)
        I0 = XM.T @ ((pi0 * (1 - pi0))[:, None] * XM)
        return dict(XM=XM, s=s, pi=pi, theta=theta_t, G=G, Gc=Gc, H=H, G12=G12, Gc12=Gc12,
                    V=None if G12 is None else G12 @ H, Vc=None if Gc12 is None else Gc12 @ H,
                    sd_theta=np.sqrt(np.diag(Sig)), sd_score=np.sqrt(np.diag(G)),
                    theta0=theta0, pi0=pi0, I0inv=np.linalg.inv(I0), rho=rho)

    # ------------------------------------------------------------------
    def battery_statistics(self, Y, setup, methods, jpos=0, alt_direction=None):
        """Statistics (large values reject) for each row of Y. Returns dict name -> (T,) array."""
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        st = setup
        XM, s = st['XM'], st['s']
        out = {}
        need_theta = any(m.startswith('SIGLE-sel') for m in methods)
        U = (Y - st['pi']) @ XM                                       # (T, s) centred scores
        if need_theta:
            # Psi_rho(X_M^T Y). Without intercept Psi_rho(X_M^T(1-Y)) = -Psi_rho(X_M^T Y) exactly; we
            # antisymmetrize to remove the solver error on (quasi-)separable responses, where the
            # penalized optimum is very flat. This is the same map up to numerical precision.
            th = 0.5 * (mle_newton(XM, Y, rho=st['rho']) - mle_newton(XM, 1 - Y, rho=st['rho']))
            D = th - st['theta']
        for m in methods:
            if m in ('SIGLE-sel', 'SIGLE-sel-chi2'):
                out[m] = np.full(len(Y), np.nan) if st['V'] is None else np.sum((D @ st['V'].T) ** 2, 1)
            elif m == 'SIGLE-sel-full':
                out[m] = np.full(len(Y), np.nan) if st['Vc'] is None else np.sum((D @ st['Vc'].T) ** 2, 1)
            elif m in ('SIGLE-sat', 'SIGLE-sat-chi2'):
                out[m] = np.full(len(Y), np.nan) if st['G12'] is None else np.sum((U @ st['G12'].T) ** 2, 1)
            elif m == 'SIGLE-sat-full':
                out[m] = np.full(len(Y), np.nan) if st['Gc12'] is None else np.sum((U @ st['Gc12'].T) ** 2, 1)
            elif m == 'Wald-1':
                out[m] = np.abs(D[:, jpos])
            elif m == 'SIGLE-sel-max':
                out[m] = np.max(np.abs(D) / st['sd_theta'], 1)
            elif m == 'Score-1':
                out[m] = np.abs(U[:, jpos])
            elif m == 'Score-max':
                out[m] = np.max(np.abs(U) / st['sd_score'], 1)
            elif m == 'Score-unweighted':
                out[m] = np.sum(U ** 2, 1)
            elif m == 'NP-oracle':
                out[m] = Y @ (self.X @ alt_direction) if alt_direction is not None else np.full(len(Y), np.nan)
            elif m == 'Naive':
                U0 = (Y - st['pi0']) @ XM
                out[m] = np.einsum('ts,sr,tr->t', U0, st['I0inv'], U0)
        return out

    # ------------------------------------------------------------------
    def battery_pvalues(self, Y_obs, Z, wZ=None, Y_cal=None, w_cal=None, cal_include_obs=True,
                        theta0=None, alt_direction=None, thetas_obs=None, methods=None, jpos=0, rho=1e-6,
                        return_setup=False):
        """p-values of all the methods for each row of Y_obs.

        Parameters
        ----------
        Y_obs : (T_obs, N) responses for which p-values are wanted (Y^obs, or draws from P_alt(.|E_M)
            to estimate the conditional power).
        Z, wZ : sample (and weights) used to estimate pi~ = E[Y | E_M] under the null (Z-sequence).
        Y_cal, w_cal : calibration sample (Y-sequence) and weights. Weights None means i.i.d. draws
            from the conditional null (rejection sampling); then cal_include_obs=True gives the estimate
            (1 + #)/(T + 1) of Eq. (3.9) (valid for every T). For the exact law (enumeration) or SEI-SLR,
            pass the importance weights P_{theta0}(y) 1_{E_M}(y).
        theta0 : null in the selected model (size s). Default 0 (global null).
        alt_direction : vartheta_alt - vartheta_0 (size d) for the NP oracle.
        thetas_obs : lasso solutions of Y_obs (size d), reused by the TT methods. Refitted if None.
        """
        methods = DEFAULT_METHODS if methods is None else list(methods)
        Y_obs = np.atleast_2d(np.asarray(Y_obs, dtype=float))
        T_obs = len(Y_obs)
        res = {}
        setup = self.sigle_setup(Z, wZ, theta0=theta0, rho=rho)
        calib_methods = [m for m in methods if not (m in ('Naive', 'TT-1', 'TT-Bonferroni') or m.endswith('-chi2'))]
        if setup is None:                     # no state of E_M was available: zeta := 1
            for m in methods:
                res[m] = np.ones(T_obs)
            return (res, None) if return_setup else res
        stat_obs = self.battery_statistics(Y_obs, setup, methods, jpos, alt_direction)
        if Y_cal is None:
            Y_cal, w_cal = Z, wZ
        stat_cal = self.battery_statistics(Y_cal, setup, calib_methods, jpos, alt_direction)
        for m in calib_methods:
            if np.all(np.isnan(stat_obs[m])):
                res[m] = np.ones(T_obs)
                continue
            res[m] = tail_probability(stat_obs[m], stat_cal[m], w_cal, include_obs=cal_include_obs)
        s = setup['s']
        for m in methods:
            if m == 'Naive':
                res[m] = scipy.stats.chi2.sf(stat_obs[m], s)
            elif m.endswith('-chi2'):
                res[m] = np.ones(T_obs) if np.all(np.isnan(stat_obs[m])) else scipy.stats.chi2.sf(stat_obs[m], s)
        tt = [m for m in methods if m.startswith('TT')]
        if tt:
            theta0_full = np.zeros(self.X.shape[1])
            theta0_full[self.M] = setup['theta0']
            if thetas_obs is None:
                thetas_obs = batch_l1_logistic(self.X, Y_obs, self.lamb)[0]
            for m in tt:
                res[m] = self.taylor_pvalues_from_thetas(Y_obs, thetas_obs, theta0_full,
                                                         mode='Bonferroni' if m == 'TT-Bonferroni' else 'coordinate',
                                                         jpos=jpos)
        return (res, setup) if return_setup else res
