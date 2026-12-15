#!/bin/bash
#SBATCH --job-name sigle_expes
#SBATCH --account=a0237
#SBATCH --output outputs_expes/sigle-%A.%a-%x.%j.out   # created by submit_cscs.sh
#SBATCH --error  outputs_expes/sigle-%A.%a-%x.%j.err
#SBATCH --nodes 1                       # one array task = one node
#SBATCH --ntasks-per-node 4             # 4 independent experiments per node (one per GPU)
#SBATCH --gres gpu:4
#SBATCH --cpus-per-task 8
#SBATCH --time 02:59:59
# --array and N_EXPES are set by submit_cscs.sh (do not sbatch this file directly)

set -e
: "${N_EXPES:?submit with submit_cscs.sh}"
GPUS_PER_NODE=4
SIGLE_DIR=${SIGLE_DIR:-/capstor/store/cscs/swissai/a0237/quentin/sigle2}
RESULTS=${RESULTS:-$SIGLE_DIR/results}
EXTRA_ARGS=${EXTRA_ARGS:-}

# Each GPU task runs the experiments TASK_ID, TASK_ID + N_TASKS, TASK_ID + 2 N_TASKS, ... (stride assignment,
# so that the long SEI-SLR jobs, which are consecutive in the list, end up on different GPUs).
N_TASKS=${N_TASKS:?submit with submit_cscs.sh}

srun -ul --export=ALL --ntasks=${GPUS_PER_NODE} --gpus-per-task=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} bash -c "
    TASK_ID=\$(( SLURM_ARRAY_TASK_ID * ${GPUS_PER_NODE} + SLURM_LOCALID ))
    export CUDA_VISIBLE_DEVICES=\$SLURM_LOCALID
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
    export SIGLE_DEVICE=auto        # batched lasso on the GPU when torch sees one, numpy otherwise
    source ~/.bashrc
    conda activate scvi
    cd ${SIGLE_DIR}
    for EXPE_IDX in \$(seq \$TASK_ID ${N_TASKS} \$(( ${N_EXPES} - 1 ))); do
        echo \"[task \$TASK_ID] GPU \$CUDA_VISIBLE_DEVICES -> experiment \$EXPE_IDX\"
        python run_paper_experiments.py --expe_idx \$EXPE_IDX --out ${RESULTS} --n_jobs ${SLURM_CPUS_PER_TASK} ${EXTRA_ARGS} || echo \"experiment \$EXPE_IDX FAILED\"
    done
"
