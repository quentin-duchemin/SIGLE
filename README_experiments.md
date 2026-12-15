# SIGLE experiments: how to run

## Install
    pip install numpy scipy scikit-learn joblib tqdm matplotlib
(PyTorch is no longer needed. scikit-learn >= 1.8 and older versions are both supported.)

## Smoke test (≈20 min on 2 cores, tiny sample sizes; Setting 2 shrunk to N=12)
    python run_paper_experiments.py --all --quick --n_jobs 4
    python make_paper_figures.py --res results_quick --out figures_quick

## Full run (4 GPUs per node)
From the SIGLE directory:

    bash submit_cscs.sh                                                   # full run
    EXTRA_ARGS="--quick" RESULTS=$PWD/results_quick bash submit_cscs.sh   # 10-min smoke test first
    python make_paper_figures.py --res results --out figures

`submit_cscs.sh` submits `sigle_enum.sbatch` (lasso on all 2^20 responses of Setting 2), then
`sigle_array.sbatch`. 

GPU use: the batched lasso (rejection sampling, enumeration) runs in PyTorch on the GPU when one is
visible (`SIGLE_DEVICE=auto`; `SIGLE_DEVICE=cpu` forces numpy). Results are identical to the numpy path.
SEI-SLR is sequential (one lasso per iteration) and stays on CPU; the rest (MLEs, p-values) is CPU numpy.

Or by hand: `--list`, `--n_expes`, `--expe_idx i`, `--group g` (see the docstring of
run_paper_experiments.py). Jobs are resumable: an existing pickle is skipped (use --force to redo).
Main knobs: `--reps` (replicates of Y^obs, default 20), `--target_null` / `--target_alt` (accepted
rejection-sampling states wanted, default 5000 / 2000), `--T_null` / `--T_alt` (max proposals, 5e6),
`--T_sa` (SEI-SLR iterations, 5e5).

## What each figure / table is
| output | paper item |
|---|---|
| fig1_intro | Figure 1 |
| setting1_null_calibration | Fig. cali-null (a); (b) is p(Y^obs) over replicates |
| setting1_power_curves (+ setting1_power.csv) | Fig. power-nu (localized / disseminated), with error bars over replicates, data splitting, oracles |
| setting1_cdf_localized / _disseminated | Figs. power-localized / power-disseminated |
| setting1_nonglobal_null (+ csv) | NEW: level at a non-global simple null theta0 = 0.5 e_1 |
| setting2_exact (+ csvs) | Setting 2 **exact** (full enumeration of {0,1}^20): level, power, null CDF, |E_M| sizes, non-global null |
| setting2_seislr_diagnostics (+ csv) | NEW: SEI-SLR vs the exact conditional law (coverage, TV distance, p-value error), legacy vs theory parameters |
| appendix_statistics | Appendix C (diag vs full covariance; null density vs chi2) |
| appendix_clt_calibration | Appendix D.4 (chi2 calibration, lambda = 0.1, 0.5) |
| appendix_condition1_DN (+ csv) | NEW: exact D_N of condition (1) vs Lemma D.3 bounds |
| ellipse | Figure ellipse |
| runtimes.csv | runtime table |

## Power definition
For each replicate r, Y^obs ~ P_alt gives M_r. The job computes the **conditional power**
P_alt(p <= alpha | E_{M_r}) from draws of P_alt(.|E_{M_r}) (rejection sampling); the curves average it over
replicates, counting 0 when no test is performed (M empty / X_M rank deficient). This equals the
unconditional probability P_alt(a test is performed and rejects), the same quantity as for data splitting.
