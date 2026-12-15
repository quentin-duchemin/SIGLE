import os
from collections import OrderedDict

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm

from .tools import *


# ---------------------------------------------------------------------------
# Module-level workers (picklable for joblib)
# ---------------------------------------------------------------------------
def _rs_worker(X, lamb, Mmask, sig, n_prop, seed, eq_tol):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    Y = (rng.random((n_prop, n)) < sig).astype(np.int8)
    codes, th, conv = batch_selection(X, Y, lamb, tol=eq_tol)
    keep = (codes == Mmask) & conv
    return Y[keep], th[keep]


def _enum_worker(X, lamb, ks, eq_tol):
    n, d = X.shape
    Y = states_from_integers(ks, n)
    codes, th, conv = batch_selection(X, Y, lamb, tol=eq_tol)
    codes[~conv] = -1
    return codes, th.astype(np.float32)


class Sampling:
    """Sampling states in the selection event E_M.

    - Rejection sampling ('RS', `SEI_by_sampling`): i.i.d. draws from the conditional law
      P_sig( . | E_M), exact for any number of draws.
    - Simulated annealing ('SA', `SEI_SLR`): Algorithm 1 (SEI-SLR). Its states are asymptotically
      uniform on E_M and must be reweighted by P_null (Proposition 4.3).
    - Exhaustive enumeration (`enumerate_hypercube`): all 2^N responses, for small N. Gives the exact
      conditional laws, used as ground truth.
    """

    def __init__(self, sampling_algorithm):
        if sampling_algorithm is None:
            sampling_algorithm = 'RS' if (self.X).shape[1] <= 15 else 'SA'
        self.sampling_algorithm = sampling_algorithm

    def change_sampling_algorithm(self, sampling_algorithm):
        self.sampling_algorithm = sampling_algorithm

    # ------------------------------------------------------------------
    # Membership
    # ------------------------------------------------------------------
    def selection_of(self, y):
        """(M_hat(y), lasso solution) for a response y; (None, None) if y is constant."""
        codes, th, conv = batch_selection(self.X, np.asarray(y)[None, :], self.lamb, tol=self.eq_tol)
        if codes[0] < 0 or not conv[0]:
            return None, None
        return np.flatnonzero((codes[0] >> np.arange(self.X.shape[1])) & 1), th[0]

    def in_selection_event(self, y):
        M, _ = self.selection_of(y)
        return M is not None and mask_of(M) == mask_of(self.M)

    # ------------------------------------------------------------------
    # Rejection sampling
    # ------------------------------------------------------------------
    def SEI_by_sampling(self, sig, nb_ite=100000, seed=None, n_jobs=-1, return_thetas=False,
                        return_n_proposals=False, chunk=5000, target_accept=None):
        """Rejection sampling: draws from P_sig and keeps the draws that lie in E_M.

        nb_ite : maximal number of proposals.
        target_accept : if given, stop as soon as this many states are accepted (rounds of
            n_workers * chunk proposals). The accepted states are still i.i.d. from P_sig(.|E_M) given their
            number, since the stopping rule only depends on the count (cf. remark after Prop. 3.1).
        Returns the accepted states (i.i.d., with repetitions) [, their lasso solutions] [, #proposals].
        """
        from joblib import effective_n_jobs
        self.sampling_algorithm = 'RS'
        ss = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        n_workers = max(1, effective_n_jobs(n_jobs))
        if gpu_backend() is not None:          # one process feeding the GPU with large batches
            n_jobs, n_workers, chunk = 1, 1, max(chunk, 200_000)
        sig = np.asarray(sig, dtype=float)
        Mmask = mask_of(self.M)
        states, thetas, n_prop = [], [], 0
        with Parallel(n_jobs=n_jobs) as par:
            while n_prop < nb_ite:
                sizes = []
                for _ in range(n_workers):
                    sz = min(chunk, nb_ite - n_prop - sum(sizes))
                    if sz > 0:
                        sizes.append(sz)
                out = par(delayed(_rs_worker)(self.X, self.lamb, Mmask, sig, sz, sd, self.eq_tol)
                          for sz, sd in zip(sizes, ss.spawn(len(sizes))))
                for st, th in out:
                    states.append(st)
                    thetas.append(th)
                n_prop += sum(sizes)
                if target_accept is not None and sum(len(x) for x in states) >= target_accept:
                    break
        n = self.X.shape[0]
        states = np.concatenate(states) if states else np.zeros((0, n), dtype=np.int8)
        thetas = np.concatenate(thetas) if thetas else np.zeros((0, self.X.shape[1]))
        res = [states]
        if return_thetas:
            res.append(thetas)
        if return_n_proposals:
            res.append(n_prop)
        return res[0] if len(res) == 1 else tuple(res)

    # ------------------------------------------------------------------
    # Exhaustive enumeration (small N)
    # ------------------------------------------------------------------
    def enumerate_hypercube(self, n_jobs=-1, chunk=4096, use_symmetry=True):
        """Lasso on all 2^N responses. Returns (codes, thetas) indexed by the integer encoding of y
        (bit i of k is y_i); codes[k] is the bitmask of M_hat(y) (-1 for the two constant vectors).

        Without intercept, theta_hat(1-y) = -theta_hat(y) and M_hat(1-y) = M_hat(y), so only half of the
        hypercube is fitted when use_symmetry is True.
        """
        n, d = self.X.shape
        assert n <= 26, "Exhaustive enumeration is only meant for small N."
        K = 1 << n
        half = K >> 1 if use_symmetry else K
        ks = np.arange(half, dtype=np.int64)    # with symmetry: all y with y_{N-1} = 0
        if gpu_backend() is not None:
            n_jobs, chunk = 1, max(chunk, 1 << 18)
        blocks = [ks[i:i + chunk] for i in range(0, half, chunk)]
        out = Parallel(n_jobs=n_jobs)(delayed(_enum_worker)(self.X, self.lamb, b, self.eq_tol)
                                      for b in tqdm(blocks, desc="enumeration"))
        codes = np.concatenate([o[0] for o in out])
        thetas = np.concatenate([o[1] for o in out])
        if use_symmetry:
            comp = (K - 1) - ks                    # complement of each fitted state
            codes_full = np.empty(K, dtype=np.int64)
            thetas_full = np.empty((K, d), dtype=np.float32)
            codes_full[ks] = codes
            thetas_full[ks] = thetas
            codes_full[comp] = codes
            thetas_full[comp] = -thetas
            codes, thetas = codes_full, thetas_full
        codes[0] = codes[K - 1] = -1
        return codes, thetas

    # ------------------------------------------------------------------
    # SEI-SLR (Algorithm 1)
    # ------------------------------------------------------------------
    def proposal_SEI_SLR(self, time, current_y, time_irreducible=0.01, p_fixed=None, rng=None):
        """Flip K = min(N, Geometric(p_t)) coordinates chosen uniformly at random.

        p_t = p_fixed if given (kernel covered by Assumption 4.2), otherwise the legacy schedule
        p_t = exp(-time_irreducible*(t+1)) (= e^{-t/T} with time_irreducible = 1/T), not covered by the theory.
        Symmetric in (x, y). Returns None if the candidate is a constant vector (the move is then
        rejected, which keeps the kernel symmetric).
        """
        rng = np.random if rng is None else rng
        n = len(current_y)
        if p_fixed is not None:
            p = p_fixed
        elif time_irreducible > 0.:
            p = np.exp(-time_irreducible * (time + 1))
        else:
            p = 1.0
        nb = min(int(rng.geometric(p=p)), n)
        idx = rng.choice(n, size=nb, replace=False)
        y = np.copy(current_y)
        y[idx] = 1 - y[idx]
        if y.sum() in (0, n):
            return None
        return y

    def SEI_SLR(self, temperature=None, delta=0.01, total_length_SEISLR_path=1500, random_start=True,
                conditioning_signs=False, seed=None, time_irreducible=None, K0=None, p_fixed=None,
                start_state=None, time_before_restart=None, cache_size=50000, verbose=True):
        """SEI-SLR (Selection Event Identification for the Sparse Logistic Regression), Algorithm 1.

        Parameters
        ----------
        temperature : callable t -> T_t, optional. Overrides K0.
        K0 : float. Temperature K0/log(t+1). Default: legacy 0.2 (Props. 4.2/4.3 need K0 >= 1 / > 2).
        delta : energy parameter (Lemma 4.1).
        total_length_SEISLR_path : number of iterations T.
        random_start : if True the chain starts at a uniform random state (independent of Y^obs,
            as required for the run producing the Z^(t)); if False it starts at Y^obs.
        start_state : explicit initial state (overrides random_start).
        p_fixed : constant parameter of the geometric proposal (theory-compliant kernel). If None the
            legacy schedule p_t = exp(-time_irreducible (t+1)) is used.
        time_before_restart : legacy restart heuristic (None = disabled, which is what Algorithm 1 does).

        Returns
        -------
        valid_y : (n_valid, N) array, the visited states that belong to E_M, one row per iteration spent
            in E_M (with repetitions, so time averages can be formed).
        last_y : (T, N) array of the whole path.
        ls_FNR : list, false negative rate of the support along the path (legacy diagnostic).
        energies : (T,) array of energies along the path.
        Also sets self.last_SEI_SLR_info = {'in_EM': bool array (T,), 'n_fits': int}.
        """
        if time_irreducible is None:
            time_irreducible = 1 / total_length_SEISLR_path
        self.sampling_algorithm = 'SA'
        if temperature is None:
            K0_ = 0.2 if K0 is None else K0
            temperature = (lambda t: K0_ / np.log(t + 1))
        rng = np.random.default_rng(seed)

        def b(x):
            return 1 - np.sqrt(np.minimum(x / delta, 1.0))

        n, p = self.X.shape
        Mmask = mask_of(self.M)
        Mset = np.asarray(self.M)
        compM = np.array([k for k in range(p) if k not in set(Mset.tolist())], dtype=int)
        cache = OrderedDict()
        n_fits = [0]

        def evaluate(y):
            key = y.tobytes()
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
            th = batch_l1_logistic(self.X, y[None, :], self.lamb)[0][0]
            n_fits[0] += 1
            M2, _, S = selection_from_theta(self.X, y, self.lamb, th, tol=self.eq_tol)
            S = np.clip(S, -1, 1)
            if conditioning_signs:
                p2 = np.mean(1 - S[Mset] * self.SM)
            else:
                p2 = np.mean(1 - np.abs(S[Mset]))
            p1 = b(1 - np.max(np.abs(S[compM]))) if len(compM) else 0.0
            E = max(0.0, p1, p2)
            inM = mask_of(M2) == Mmask
            if conditioning_signs and inM:
                inM = np.all(np.sign(S[Mset]) == self.SM)
            fn = np.mean([abs(th[k]) <= 1e-5 for k in Mset])
            val = (E, inM, fn)
            cache[key] = val
            if len(cache) > cache_size:
                cache.popitem(last=False)
            return val

        if start_state is not None:
            y = np.asarray(start_state, dtype=np.int8).copy()
        elif random_start:
            y = (rng.random(n) < 0.5).astype(np.int8)
            while y.sum() in (0, n):
                y = (rng.random(n) < 0.5).astype(np.int8)
        else:
            y = np.asarray(self.yobs, dtype=np.int8).copy()
        E_cur, in_cur, fn_cur = evaluate(y)

        T = total_length_SEISLR_path
        path = np.empty((T, n), dtype=np.int8)
        energies = np.empty(T)
        in_EM = np.empty(T, dtype=bool)
        ls_FNR = []
        last_admissible = [y.copy()] if in_cur else [np.asarray(self.yobs, dtype=np.int8).copy()]
        since_admissible = 0
        iterator = tqdm(range(T), desc="SEI-SLR") if verbose else range(T)
        for t in iterator:
            if time_before_restart is not None and since_admissible > time_before_restart:
                y = last_admissible[rng.integers(len(last_admissible))].copy()
                E_cur, in_cur, fn_cur = evaluate(y)
                since_admissible = 0
            else:
                cand = self.proposal_SEI_SLR(t, y, time_irreducible=time_irreducible, p_fixed=p_fixed, rng=rng)
                if cand is not None:
                    E_c, in_c, fn_c = evaluate(cand)
                    Tt = temperature(t + 2)
                    if rng.random() <= np.exp(-(E_c - E_cur) / Tt):
                        y, E_cur, in_cur, fn_cur = cand, E_c, in_c, fn_c
            path[t] = y
            energies[t] = E_cur
            in_EM[t] = in_cur
            ls_FNR.append(fn_cur)
            if in_cur:
                since_admissible = 0
                if time_before_restart is not None and len(last_admissible) < 10:
                    last_admissible.append(y.copy())
            else:
                since_admissible += 1
        self.last_SEI_SLR_info = {'in_EM': in_EM, 'n_fits': n_fits[0]}
        valid_y = path[in_EM]
        return valid_y, path, ls_FNR, energies
