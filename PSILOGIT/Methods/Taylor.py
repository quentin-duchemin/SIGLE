import numpy as np
from joblib import Parallel, delayed

from ..tools import *


class Taylor:
    """Post-selection inference of Taylor & Tibshirani (2018) for the l1-penalized logistic regression.

    Ref: J. Taylor, R. Tibshirani. Post-selection inference for l1-penalized likelihood models.
    Can. J. Stat. 46(1):41-61, 2018.

    Changes w.r.t. the previous version of the package:
    * the truncated-normal p-value is computed in log-scale (exact in the tails); the old code
      returned p = 0 whenever the truncation interval had mass < 1e-4, which inflated TT's power;
    * 'Bonferroni' is the Bonferroni correction min(1, s * min_j p_j) (the old code used Sidak,
      1 - (1 - min p)^s, which is not valid under dependence);
    * the signs S_M are read from the KKT sub-gradient (well defined on the equicorrelation set,
      even when a coordinate of M is zero in the lasso solution).
    """

    def __init__(self):
        pass

    def _taylor_one_state(self, y, theta, theta0_full, gammas, Wnull):
        M = self.M
        XM = self.X[:, M]
        S = subgradient(self.X, y, theta, self.lamb)
        SM = np.sign(S[M])
        SM[SM == 0] = 1.0
        bhat = theta[M]
        pihat = sigmoid(self.X @ theta)
        H = XM.T @ ((pihat * (1 - pihat))[:, None] * XM)
        MM = np.linalg.inv(H)
        bbar = bhat + self.lamb * MM @ SM
        A1 = -np.diag(SM)
        b1 = -self.lamb * np.diag(SM) @ MM @ SM
        out = []
        for g in gammas:
            c = MM @ g / (g @ MM @ g)
            r = bbar - c * (g @ bbar)
            Ac, Ar = A1 @ c, A1 @ r
            vlow, vup = -np.inf, np.inf
            for j in range(len(b1)):
                if Ac[j] < 0:
                    vlow = max(vlow, (b1[j] - Ar[j]) / Ac[j])
                elif Ac[j] > 0:
                    vup = min(vup, (b1[j] - Ar[j]) / Ac[j])
            mu = g @ theta0_full[M]
            sd = np.sqrt(g @ Wnull @ g)
            out.append(((g @ bbar - mu) / sd, (vlow - mu) / sd, (vup - mu) / sd))
        return out

    def taylor_pvalues_from_thetas(self, states, thetas, theta0_full=None, mode='coordinate', jpos=0, gamma=None):
        """TT p-values for each state, given the lasso solution of each state.

        mode : 'coordinate' (test of theta_j = theta0_j with j = M[jpos], TT-1), 'Bonferroni', or
               'self-designed' with a user-given gamma.
        """
        M = self.M
        s = len(M)
        XM = self.X[:, M]
        if theta0_full is None:
            theta0_full = np.zeros(self.X.shape[1])
        signull = sigmoid(self.X @ theta0_full)
        Wnull = np.linalg.inv(XM.T @ ((signull * (1 - signull))[:, None] * XM))
        if mode == 'Bonferroni':
            gammas = list(np.eye(s))
        elif mode == 'coordinate':
            gammas = [np.eye(s)[jpos]]
        else:
            gammas = [np.asarray(gamma, dtype=float)]
        states = np.atleast_2d(np.asarray(states, dtype=float))
        R = np.array([self._taylor_one_state(y, th, theta0_full, gammas, Wnull)
                      for y, th in zip(states, np.asarray(thetas, dtype=float))])   # (T, k, 3)
        p = truncnorm_two_sided_pvalue(R[..., 0], R[..., 1], R[..., 2])          # (T, k)
        if mode == 'Bonferroni':
            return np.minimum(1.0, s * p.min(axis=1))
        return p[:, 0]

    def pval_taylor(self, states, mode='self-designed', gamma=None, show_distributions=False, thetanull=None,
                    nsamples=None, n_jobs=-1):
        """Backward-compatible wrapper (refits the lasso on each state)."""
        thetas = batch_l1_logistic(self.X, np.asarray(states, dtype=float), self.lamb)[0]
        if mode == 'self-designed':
            return self.taylor_pvalues_from_thetas(states, thetas, thetanull, mode='self-designed', gamma=gamma).tolist()
        return self.taylor_pvalues_from_thetas(states, thetas, thetanull, mode=mode).tolist()
