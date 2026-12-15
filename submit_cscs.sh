#!/bin/bash
# Submits (1) the Setting-2 enumeration, then (2) all experiments as a node array (4 per node, 1 GPU each)
# that starts once (1) has succeeded.
#
#   bash submit_cscs.sh                     # full run
#   EXTRA_ARGS="--quick" RESULTS=$PWD/results_quick bash submit_cscs.sh     # smoke test on the cluster
#
# Finished experiments are skipped, so re-running this script only redoes what is missing / timed out.
# Run it from the SIGLE directory, in the conda env (it calls python to count the jobs).
set -e
export SIGLE_DIR=${SIGLE_DIR:-$PWD}
export RESULTS=${RESULTS:-$SIGLE_DIR/results}
export EXTRA_ARGS=${EXTRA_ARGS:-}
mkdir -p outputs_expes "$RESULTS"

export N_EXPES=$(python run_paper_experiments.py --n_expes ${EXTRA_ARGS})
export ENUM_IDX=$(python run_paper_experiments.py --list ${EXTRA_ARGS} | awk '$2=="s2_enum"{print $1}')
EXPES_PER_GPU=${EXPES_PER_GPU:-4}      # ~4 experiments per GPU task fit in 1h (rerun this script to finish leftovers)
N_NODES=$(( (N_EXPES + 4 * EXPES_PER_GPU - 1) / (4 * EXPES_PER_GPU) ))
export N_TASKS=$(( 4 * N_NODES ))
LAST_NODE=$(( N_NODES - 1 ))
echo "N_EXPES=$N_EXPES on $N_NODES nodes x 4 GPUs, enumeration job index $ENUM_IDX, results in $RESULTS"

if [ -z "$ENUM_IDX" ] || [ -f "$RESULTS/s2_enum/enum.pkl" ]; then
  DEP=""; echo "no enumeration needed (or already done)"
else
  JID=$(sbatch --parsable --export=ALL sigle_enum.sbatch); DEP="--dependency=afterok:${JID}"
  echo "enumeration: job $JID"
fi
AID=$(sbatch --parsable --export=ALL --array=0-${LAST_NODE} ${DEP} sigle_array.sbatch)
echo "experiments: array job $AID (the enumeration index is skipped: its pickle already exists)"
echo "afterwards:  python make_paper_figures.py --res $RESULTS --out figures"
