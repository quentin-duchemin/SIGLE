#!/bin/bash
#SBATCH --job-name sigle_enum
#SBATCH --account=a0237
#SBATCH --output outputs_expes/sigle_enum-%j.out
#SBATCH --error  outputs_expes/sigle_enum-%j.err
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --gres gpu:1
#SBATCH --cpus-per-task 8
#SBATCH --time 00:59:59
# Lasso on all 2^20 responses of Setting 2 (needed by the s2_exact and s2_sa jobs).

set -e
SIGLE_DIR=${SIGLE_DIR:-/capstor/store/cscs/swissai/a0237/quentin/sigle2}
RESULTS=${RESULTS:-$SIGLE_DIR/results}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export SIGLE_DEVICE=auto
source ~/.bashrc
conda activate scvi
cd ${SIGLE_DIR}
python run_paper_experiments.py --expe_idx ${ENUM_IDX} --out ${RESULTS} --n_jobs ${SLURM_CPUS_PER_TASK} ${EXTRA_ARGS:-}
