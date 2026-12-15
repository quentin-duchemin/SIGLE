import warnings

import numpy as np
import sklearn
from scipy.special import expit, log_ndtr
from sklearn.linear_model import LinearRegression, LogisticRegression

# ---------------------------------------------------------------------------
# scikit-learn compatibility: `penalty` is deprecated from 1.8 on (use l1_ratio)
# ---------------------------------------------------------------------------
_SK_VERSION = tuple(int(v) for v in sklearn.__version__.split(".")[:2])
_SK_NEW_PENALTY_API = _SK_VERSION >= (1, 8)

DEFAULT_LASSO_TOL = 1e-6        # liblinear tolerance (default 1e-4 is too loose for |S_k|=1 tests)
DEFAULT_EQUICORR_TOL = 1e-3     # tolerance on | |S_k| - 1 | to declare k in the equicorrelation set


def make_logistic(lamb=None, penalty="l1", C=None, tol=DEFAULT_LASSO_TOL):
    """Version-agnostic liblinear logistic regression without intercept.

    For penalty='l1', the objective is  sum_i loss_i + lamb * ||theta||_1  (C = 1/lamb).
    For penalty='l2', the objective is  sum_i loss_i + ||theta||_2^2 / (2C).
    """
    if C is None:
        C = 1.0 / lamb
    if _SK_NEW_PENALTY_API:
        kw = dict(l1_ratio=1.0 if penalty == "l1" else 0.0)
    else:
        kw = dict(penalty=penalty)
    return LogisticRegression(C=C, solver="liblinear", fit_intercept=False, tol=tol, **kw)


def fit_l1_logistic(X, y, lamb, tol=DEFAULT_LASSO_TOL):
    """Solution of the sparse logistic regression (SLR). Returns None if y is constant."""
    y = np.asarray(y)
    if y.min() == y.max():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make_logistic(lamb=lamb, penalty="l1", tol=tol).fit(X, y).coef_[0].copy()


def subgradient(X, y, theta, lamb):
    """S(Y, X, lambda) = X^T (Y - sigma(X theta)) / lambda  (Proposition 2.1)."""
    return X.T @ (np.asarray(y, dtype=float) - expit(X @ theta)) / lamb


def selection_from_theta(X, y, lamb, theta, tol=DEFAULT_EQUICORR_TOL):
    """Equicorrelation set M and signs S_M from a lasso solution."""
    S = subgradient(X, y, theta, lamb)
    M = np.where(np.abs(1 - np.abs(S)) < tol)[0]
    return M, np.sign(S[M]), S


def mask_of(M):
    """Integer bitmask encoding a set of indices (d <= 62)."""
    return int(sum(1 << int(k) for k in M))


def mle_newton(XM, Y, rho=1e-6, max_iter=200, tol=1e-16):
    """Batched l2-penalized logistic MLE  Psi_rho(X_M^T y)  for many response vectors at once.

    Minimizes  sum_i xi(x_i^T theta) - y^T X_M theta + rho/2 ||theta||^2  (strictly convex, so
    the minimizer is unique and the map Y -> Psi_rho(X_M^T Y) is a fixed map, as required by
    Proposition 3.1).  Damped Newton with backtracking, vectorized over the rows of Y.

    Parameters
    ----------
    XM : (N, s) array
    Y : (T, N) array of responses (entries may be in [0,1], e.g. a conditional mean)
    """
    XM = np.asarray(XM, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    T, N = Y.shape
    s = XM.shape[1]
    eta = Y @ XM                                   # (T, s) sufficient statistics
    theta = np.zeros((T, s))
    I = np.eye(s)

    def objective(th, et):
        u = th @ XM.T                              # (T, N)
        return np.logaddexp(0, u).sum(1) - np.einsum("ts,ts->t", et, th) + 0.5 * rho * (th ** 2).sum(1)

    f = objective(theta, eta)
    active = np.ones(T, dtype=bool)
    for _ in range(max_iter):
        if not active.any():
            break
        th = theta[active]
        p = expit(th @ XM.T)
        grad = p @ XM - eta[active] + rho * th
        w = p * (1 - p)
        H = np.einsum("tn,ns,nr->tsr", w, XM, XM) + rho * I
        step = np.linalg.solve(H, grad[..., None])[..., 0]
        dec = np.einsum("ts,ts->t", grad, step)    # Newton decrement^2
        t = np.ones(len(th))
        f_old = f[active]
        new = th - step
        et = eta[active]
        f_new = objective(new, et)
        for _ in range(40):                        # backtracking (Armijo)
            bad = f_new > f_old - 1e-4 * t * dec
            if not bad.any():
                break
            t[bad] *= 0.5
            new[bad] = th[bad] - t[bad, None] * step[bad]
            f_new[bad] = objective(new[bad], et[bad])
        idx = np.flatnonzero(active)
        theta[idx] = new
        f[idx] = f_new
        active[idx[dec < tol]] = False
    return theta


def log_proba(Y, pi):
    """log P_pi(Y) for each row of Y (product of Bernoulli(pi_i))."""
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    pi = np.clip(np.asarray(pi, dtype=float), 1e-300, 1 - 1e-16)
    return Y @ np.log(pi) + (1 - Y) @ np.log1p(-pi)


def normalized_weights(logw):
    """exp(logw) normalized to sum to one, computed stably. Returns zeros if logw is empty."""
    logw = np.asarray(logw, dtype=float)
    if logw.size == 0 or not np.isfinite(logw).any():
        return np.zeros_like(logw)
    w = np.exp(logw - np.max(logw[np.isfinite(logw)]))
    w[~np.isfinite(logw)] = 0.0
    return w / w.sum()


def tail_probability(stat_obs, stat_null, w_null=None, include_obs=False, rtol=1e-6):
    """Monte Carlo / exact upper-tail probability  P_null[ stat >= stat_obs ]  (ties counted).

    - w_null None, include_obs True : (1 + #{t: stat_t >= stat_obs}) / (T+1)  (Eq. (3.9), valid for any T
      when the null samples are i.i.d. from the conditional null, Proposition 3.1).
    - w_null given : sum_t w_t 1{stat_t >= stat_obs} / sum_t w_t   (importance-weighted, or exact when
      the null sample is the whole selection event with weights P_null).
    Floating-point ties (e.g. SIGLE(Y) = SIGLE(1-Y) at the global null) are treated as ties with a
    relative tolerance rtol.
    """
    stat_obs = np.atleast_1d(np.asarray(stat_obs, dtype=float))
    stat_null = np.asarray(stat_null, dtype=float)
    thr = stat_obs - rtol * (1.0 + np.abs(stat_obs))
    order = np.argsort(stat_null)
    s_sorted = stat_null[order]
    idx = np.searchsorted(s_sorted, thr, side="left")       # first null >= thr
    if w_null is None:
        T = len(stat_null)
        count = T - idx
        if include_obs:
            return (1.0 + count) / (T + 1.0)
        return count / max(T, 1)
    w = np.asarray(w_null, dtype=float)[order]
    cw = np.concatenate([[0.0], np.cumsum(w)])
    tot = cw[-1]
    if tot <= 0:
        return np.ones_like(stat_obs)
    return (tot - cw[idx]) / tot


def _log_diff_exp(a, b):
    """log(exp(a) - exp(b)) for a >= b (elementwise)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return a + np.log1p(-np.exp(np.minimum(b - a, 0.0)))


def truncnorm_two_sided_pvalue(z, a, b):
    """Two-sided p-value 2 min(F, 1-F) with F the CDF at z of N(0,1) truncated to [a, b].

    Numerically stable in the tails (works in log scale), unlike a naive ratio of normal CDFs.
    """
    z, a, b = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (z, a, b)))
    z = np.clip(z, a, b)
    # Use the reflection x -> -x so that the interval is never far in the right tail.
    flip = (a + b) > 0
    za, aa, bb = np.where(flip, -z, z), np.where(flip, -b, a), np.where(flip, -a, b)
    # Now the interval [aa, bb] has aa + bb <= 0, so log cdfs are accurate.
    log_den = _log_diff_exp(log_ndtr(bb), log_ndtr(aa))
    log_num = _log_diff_exp(log_ndtr(za), log_ndtr(aa))
    with np.errstate(invalid="ignore"):
        F = np.exp(log_num - log_den)
    F = np.clip(np.nan_to_num(F, nan=0.5), 0.0, 1.0)
    return np.minimum(1.0, 2 * np.minimum(F, 1 - F))


# ---------------------------------------------------------------------------
# Legacy helpers (kept for backward compatibility)
# ---------------------------------------------------------------------------
class LogitRegressionContinuous(LinearRegression):

    def fit(self, x, p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        y = np.log(p / (1 - p))
        return super().fit(x, y)

    def predict(self, x):
        y = super().predict(x)
        return 1 / (np.exp(-y) + 1)


def binary_encoding(yt):
    """Computes the integer encoded by the vector of bits yt (yt[0] is the least significant bit)."""
    res = 0
    for el in yt[::-1]:
        res *= 2
        res += int(el)
    return res


def binary_encoding_inv(binary, n):
    """Inverse of 'binary_encoding'."""
    return ((int(binary) >> np.arange(n)) & 1).astype(float)


def states_from_integers(ks, n):
    """Rows of bits for an array of integers (bit i of k is y_i)."""
    ks = np.asarray(ks, dtype=np.int64)
    return ((ks[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)


def sigmoid1(u):
    """Derivative of the sigmoid function."""
    s = expit(u)
    return s * (1 - s)


def sigmoid(u):
    """Sigmoid function (overflow-safe)."""
    return expit(u)


def get_equicorrelation_set(yobs, X, lamb, vartheta, tol=DEFAULT_EQUICORR_TOL):
    M, SM, _ = selection_from_theta(X, yobs, lamb, vartheta, tol=tol)
    return M, SM


def equalset(A, B):
    """True iff the sets of integers A and B are equal."""
    return set(np.asarray(A).tolist()) == set(np.asarray(B).tolist())


def logtemp(x):
    """Legacy temperature 0.2/log(t+1), i.e. K0 = 0.2 (below the K0 >= 1 required by Prop. 4.2)."""
    return 0.2 / np.log(x + 1)


def compute_proba(z, bern):
    """Legacy: P_bern(z) * 2^n. Prefer log_proba (no overflow)."""
    return np.exp(log_proba(z, bern)[0] - len(bern) * np.log(0.5))


def compute_log_proba(z, bern):
    return log_proba(z, bern)[0]


# ---------------------------------------------------------------------------
# Optional GPU backend (PyTorch) for the batched lasso, the hot spot of rejection sampling / enumeration.
#   SIGLE_DEVICE=cpu     -> numpy (default when no GPU)
#   SIGLE_DEVICE=cuda    -> torch on the visible GPU (default when torch + CUDA are available)
# ---------------------------------------------------------------------------
import os as _os


def gpu_backend():
    """torch.device to use, or None for the numpy backend."""
    want = _os.environ.get("SIGLE_DEVICE", "auto").lower()
    if want == "cpu":
        return None
    try:
        import torch
    except ImportError:
        return None
    if want == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else None
    return torch.device(want)


def _batch_l1_logistic_torch(X, Y, lamb, max_iter, tol, device, chunk=200_000):
    import torch
    Xt = torch.as_tensor(np.asarray(X, dtype=np.float64), device=device)
    L = 0.25 * float(torch.linalg.matrix_norm(Xt, ord=2)) ** 2
    step = 1.0 / L
    out_th, out_conv = [], []
    for i in range(0, len(Y), chunk):
        Yt = torch.as_tensor(np.asarray(Y[i:i + chunk], dtype=np.float64), device=device)
        B = Yt.shape[0]
        YX = Yt @ Xt
        th = torch.zeros((B, Xt.shape[1]), dtype=torch.float64, device=device)
        z = th.clone()
        t = torch.ones(B, dtype=torch.float64, device=device)
        active = torch.ones(B, dtype=torch.bool, device=device)
        for it in range(max_iter):
            # full-batch update (cheap on GPU); frozen rows are masked out
            g = torch.sigmoid(z @ Xt.T) @ Xt - YX
            new = z - step * g
            new = torch.sign(new) * torch.clamp(new.abs() - step * lamb, min=0.0)
            restart = ((z - new) * (new - th)).sum(1) > 0
            tn = 0.5 * (1 + torch.sqrt(1 + 4 * t ** 2))
            mom = ((t - 1) / tn).masked_fill(restart, 0.0)
            tn = tn.masked_fill(restart, 1.0)
            done = (new - th).abs().amax(1) < tol
            upd = active.unsqueeze(1)
            z = torch.where(upd, new + mom.unsqueeze(1) * (new - th), z)
            th = torch.where(upd, new, th)
            t = torch.where(active, tn, t)
            active = active & ~done
            if it % 50 == 0 and not bool(active.any()):
                break
        conv = (~active).cpu().numpy()
        out_th.append(th.cpu().numpy())
        out_conv.append(conv)
    return np.concatenate(out_th), np.concatenate(out_conv)


def batch_l1_logistic(X, Y, lamb, max_iter=3000, tol=1e-10, theta0=None):
    """Sparse logistic regression for many responses at once (accelerated proximal gradient with
    adaptive restart), objective  sum_i loss_i + lamb ||theta||_1  without intercept.

    Much faster than one liblinear call per response when d is small (rejection sampling, enumeration).
    Returns (thetas (B, d), converged (B,) bool). Rows of Y that are constant are returned with
    converged=False (the lasso solution may not be finite-sample computable by liblinear either).
    """
    X = np.asarray(X, dtype=float)
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    B, N = Y.shape
    dev = gpu_backend()
    if dev is not None and theta0 is None and B >= 256:     # single rows (SEI-SLR) stay on CPU
        th, conv = _batch_l1_logistic_torch(X, Y, lamb, max_iter, tol, dev)
        conv[Y.min(1) == Y.max(1)] = False
        return th, conv
    d = X.shape[1]
    L = 0.25 * np.linalg.norm(X, 2) ** 2
    step = 1.0 / L
    th = np.zeros((B, d)) if theta0 is None else np.array(theta0, dtype=float)
    z = th.copy()
    t = np.ones(B)
    active = np.ones(B, dtype=bool)
    YX = Y @ X
    for it in range(max_iter):
        a = np.flatnonzero(active)
        if a.size == 0:
            break
        za = z[a]
        g = expit(za @ X.T) @ X - YX[a]
        new = za - step * g
        new = np.sign(new) * np.maximum(np.abs(new) - step * lamb, 0.0)
        old = th[a]
        # adaptive restart (O'Donoghue & Candes): restart momentum when it goes uphill
        restart = np.einsum('bd,bd->b', za - new, new - old) > 0
        tn = 0.5 * (1 + np.sqrt(1 + 4 * t[a] ** 2))
        mom = ((t[a] - 1) / tn)[:, None]
        mom[restart] = 0.0
        tn[restart] = 1.0
        z[a] = new + mom * (new - old)
        th[a] = new
        t[a] = tn
        done = np.max(np.abs(new - old), axis=1) < tol
        active[a[done]] = False
    conv = ~active
    const = (Y.min(1) == Y.max(1))
    conv[const] = False
    return th, conv


def batch_selection(X, Y, lamb, tol=DEFAULT_EQUICORR_TOL, **kw):
    """Bitmask codes of M_hat(y) for each row of Y (-1 for constant rows) and the lasso solutions."""
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    th, conv = batch_l1_logistic(X, Y, lamb, **kw)
    S = (Y - expit(th @ X.T)) @ X / lamb
    inM = np.abs(1 - np.abs(S)) < tol
    codes = inM.astype(np.int64) @ (1 << np.arange(X.shape[1], dtype=np.int64))
    codes[Y.min(1) == Y.max(1)] = -1
    return codes, th, conv
