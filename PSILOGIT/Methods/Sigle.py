import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
import scipy
import scipy as sc
import scipy.stats
from tqdm import tqdm
from joblib import Parallel, delayed
from ..tools import *
from .FiguresSigle import FiguresSigle

class Sigle(FiguresSigle):
    """Class implementing the Post-Selection Inference procedure proposed with the SIGLE method in both the selected and the saturated model.
    """
    
    def __init__(self):
        pass   

    def params_saturated(self, bern, states):
        """(G~_N)^{-1/2} and pi~ = E[Y | E_M] under P_bern, from states of E_M.

        If sampling_algorithm == 'SA' the states are reweighted by P_bern (log-scale, no overflow);
        if 'RS' they are i.i.d. from the conditional law and are simply averaged.
        """
        states = np.asarray(states, dtype=float)
        if self.sampling_algorithm == 'SA':
            w = normalized_weights(log_proba(states, bern))
        else:
            w = np.full(len(states), 1.0 / len(states))
        barpi = w @ states
        XM = self.X[:, self.M]
        tildeGN = XM.T @ ((barpi * (1 - barpi))[:, None] * XM)
        evals, evecs = np.linalg.eigh(tildeGN)
        tildeGN_12 = (evecs / np.sqrt(evals)) @ evecs.T
        return tildeGN_12, barpi

    def compute_theta_bar(self, barpi, grad_descent={'lr':0.01,'return_gaps':True,'max_ite':100}):
        """Computes :math:`\overline \\theta(\\theta^*) \in \mathbb R^s` which is the unique vector satisfying :math:`\mathbf X_M^{\\top}\sigma(\mathbf X_M \overline \\theta (\\theta^*))=\mathbf X_M^{\\top} \overline \pi^{\\theta^*}` 
        where :math:`\overline \pi^{\\theta^*}` is the input parameter 'barpi'.
        Parameters
        ----------
        barpi: vector
            :math:`\overline \pi^{\\theta^*}`
        """
        matXtrue = self.X[:,self.M]
        model = LogitRegressionContinuous()
        model.fit(matXtrue, barpi)
        tildetheta = model.coef_

        gaps = []
        if np.max(np.abs(sigmoid(matXtrue @ tildetheta) -  barpi))>1e-3:
            L = (1/4) * np.linalg.norm(matXtrue.T @  matXtrue, ord=2) * np.sqrt( np.sum( ((np.sum(np.abs(matXtrue),axis=1))**2)))
            def grad(the):
                return (matXtrue.T @ np.diag(sigmoid1(matXtrue@the)) @ matXtrue @ matXtrue.T @ (sigmoid(matXtrue @ the)-barpi))
            count = 0
            gap = np.max(np.abs(matXtrue.T @ (sigmoid(matXtrue@tildetheta) - barpi)))
            lr = grad_descent['lr']
            while (count<grad_descent['max_ite'] and gap>1e-3):
                tildetheta = tildetheta - (lr / L) * grad(tildetheta)
                gap = np.max(np.abs(matXtrue.T @ (sigmoid(matXtrue@tildetheta) - barpi)))
                count += 1
                gaps.append(gap)
        return (tildetheta, gaps)
    
    def upper_bound_condition_CCLT(self, states, barpi, tildeGN_12, weights=None):
        """Legacy diagnostic (fixed: undefined X/M and outer products). Prefer exact_DN."""
        states = np.asarray(states, dtype=float)
        n = self.X.shape[0]
        XM = self.X[:, self.M]
        w = np.full(len(states), 1 / len(states)) if weights is None else np.asarray(weights) / np.sum(weights)
        C = states - barpi
        barcov = (C * w[:, None]).T @ C
        coarse_upper_bound, upper_bound = 0, 0
        for i in range(1, n + 1):
            B = XM[:i, :].T @ barcov[:i, :i] @ XM[:i, :]
            coarse_upper_bound += np.abs(1 - 2 * barpi[i - 1]) * np.sqrt(np.linalg.norm(B))
            upper_bound += np.sqrt(barpi[i - 1] * (1 - barpi[i - 1])) * np.abs(1 - 2 * barpi[i - 1]) * \
                np.sqrt(max(np.trace(tildeGN_12 @ B @ tildeGN_12), 0))
        coarse_upper_bound /= np.max(np.linalg.norm(XM, axis=0)) * np.sqrt(n) * np.sqrt(len(self.M))
        upper_bound /= n * np.sqrt(len(self.M))
        return coarse_upper_bound, upper_bound

    @staticmethod
    def exact_DN(states, probs, order=None):
        """Exact D_N^nu = sum_i E[ | E[y_i | y_<i] - pi_i | ] under the law putting mass probs on states
        (normalized), e.g. the exact conditional law on E_M obtained by enumeration (condition (1) of
        Theorems D.1/D.2, Lemma D.3).
        """
        Y = np.asarray(states, dtype=np.int64)
        if order is not None:
            Y = Y[:, order]
        P = np.asarray(probs, dtype=float)
        P = P / P.sum()
        n = Y.shape[1]
        pibar = P @ Y
        DN = 0.0
        prefix = np.zeros(len(Y), dtype=np.int64)
        for i in range(n):
            # group by prefix y_1..y_{i-1}
            uniq, inv = np.unique(prefix, return_inverse=True)
            mass = np.bincount(inv, weights=P, minlength=len(uniq))
            m1 = np.bincount(inv, weights=P * Y[:, i], minlength=len(uniq))
            cond = m1 / np.maximum(mass, 1e-300)
            DN += np.sum(mass * np.abs(cond - pibar[i]))
            prefix = prefix * 2 + Y[:, i]
        return DN

    def pval_SIGLE(self, states, barpi=None, l2_regularization=1e-6,
                   grad_descent={'lr': 0.01, 'return_gaps': False, 'max_ite': 100},
                   statesnull=None, signull=None, n_jobs=-1, return_stats=False, theta0=None,
                   statesZ=None, cal_include_obs=None):
        """SIGLE p-values (selected and saturated models) for each row of `states` (backward compatible).

        statesnull : calibration sample (Y-sequence). If None, the chi2_s quantile is used (CLT).
        statesZ : sample used to estimate pi~ (Z-sequence). If None, pi~ = barpi is used through a
            one-point Z sample (legacy interface).
        signull : null mean (used for the SA importance weights).
        """
        if statesZ is None:
            Z, wZ = np.asarray(barpi, dtype=float)[None, :], None
        else:
            Z = np.asarray(statesZ, dtype=float)
            wZ = normalized_weights(log_proba(Z, signull)) if self.sampling_algorithm == 'SA' else None
        if statesnull is None:
            methods = ['SIGLE-sel-chi2', 'SIGLE-sat-chi2']
            res = self.battery_pvalues(states, Z, wZ, methods=methods, theta0=theta0, rho=l2_regularization)
            return res['SIGLE-sel-chi2'].tolist(), res['SIGLE-sat-chi2'].tolist()
        statesnull = np.asarray(statesnull, dtype=float)
        if self.sampling_algorithm == 'SA':
            w = normalized_weights(log_proba(statesnull, signull))
            inc = False if cal_include_obs is None else cal_include_obs
        else:
            w = None
            inc = True if cal_include_obs is None else cal_include_obs
        methods = ['SIGLE-sel', 'SIGLE-sat']
        res, setup = self.battery_pvalues(states, Z, wZ, Y_cal=statesnull, w_cal=w, cal_include_obs=inc,
                                          methods=methods, theta0=theta0, rho=l2_regularization, return_setup=True)
        if return_stats:
            so = self.battery_statistics(states, setup, methods)
            sn = self.battery_statistics(statesnull, setup, methods)
            return (res['SIGLE-sel'].tolist(), res['SIGLE-sat'].tolist(), so['SIGLE-sel'], sn['SIGLE-sel'],
                    so['SIGLE-sat'], sn['SIGLE-sat'])
        return res['SIGLE-sel'].tolist(), res['SIGLE-sat'].tolist()
