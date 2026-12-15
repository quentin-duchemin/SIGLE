import pickle

import numpy as np
from sklearn.linear_model import LogisticRegressionCV

from PSILOGIT.Methods import Methods
from .Sampling import Sampling
from .tools import *


class PSILOGIT(Methods, Sampling):
    """Post-selection inference in the logistic model with l1 penalty (SIGLE and benchmarks).

    Parameters
    ----------
    regularization : float (or list of floats for a CV choice, legacy)
    truetheta : (d,) true parameter used to draw Y^obs (ignored if yobs is given)
    X : (N, d) design; drawn i.i.d. N(0,1) if None
    n, p : size of the design when X is None
    yobs : observed response; drawn from P_truetheta if None
    M, SM : selected set and signs (computed from yobs if None)
    seed : legacy single seed used for both the design and the response (old behaviour)
    design_seed, data_seed : separate seeds for the design and for Y^obs. Use them to keep the design
        fixed while replicating Y^obs (fixed-design experiments).
    lasso_tol, eq_tol : liblinear tolerance and tolerance used to define the equicorrelation set.
    """

    def __init__(self, regularization=1, truetheta=None, X=None, n=None, p=None, yobs=None, M=None, SM=None,
                 sampling_algorithm=None, seed=1, design_seed=None, data_seed=None,
                 lasso_tol=DEFAULT_LASSO_TOL, eq_tol=DEFAULT_EQUICORR_TOL):
        super(Methods, self).__init__()
        self.lasso_tol = lasso_tol
        self.eq_tol = eq_tol
        legacy = design_seed is None and data_seed is None
        if legacy:
            np.random.seed(seed)
        if X is None:
            assert n is not None, 'If the design is not specified, you need to provide n.'
            assert p is not None, 'If the design is not specified, you need to provide p.'
            X = np.random.normal(0, 1, (n, p)) if legacy else \
                np.random.default_rng(design_seed).standard_normal((n, p))
        self.X = np.asarray(X, dtype=float)
        n, p = self.X.shape
        self.truetheta = None if truetheta is None else np.asarray(truetheta, dtype=float)
        self.sig = None if self.truetheta is None else sigmoid(self.X @ self.truetheta)
        if yobs is None and M is None:
            u = np.random.rand(n) if legacy else np.random.default_rng(data_seed).random(n)
            yobs = (u <= self.sig).astype(np.int8)
        self.yobs = None if yobs is None else np.asarray(yobs, dtype=np.int8)

        if np.shape(regularization) == ():
            self.lamb = float(regularization)
        else:   # legacy: lambda chosen by 2-fold CV (the selection event then ignores the CV step)
            model = LogisticRegressionCV(Cs=[1. / l for l in regularization], cv=2, penalty='l1',
                                         solver='liblinear', fit_intercept=False)
            model.fit(self.X, self.yobs)
            self.lamb = 1 / model.C_[0]

        if M is None:
            th, conv = batch_l1_logistic(self.X, self.yobs[None, :], self.lamb)
            self.theta_obs = th[0] if conv[0] else None
            if self.theta_obs is None:
                self.M, self.SM = np.array([], dtype=int), np.array([])
            else:
                self.M, self.SM, _ = selection_from_theta(self.X, self.yobs, self.lamb, self.theta_obs,
                                                          tol=self.eq_tol)
        else:
            self.M = np.asarray(M, dtype=int)
            self.SM = SM
        Sampling.__init__(self, sampling_algorithm)

    @property
    def XM(self):
        return self.X[:, self.M]

    def is_testable(self):
        """True iff M is non-empty and X_M has full column rank."""
        return len(self.M) > 0 and np.linalg.matrix_rank(self.XM) == len(self.M)

    def save_model(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load_model(filename):
        with open(filename, 'rb') as f:
            return pickle.load(f)
