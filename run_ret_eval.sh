#!/usr/bin/env bash

# Fix default conda environment to NLPA2
source /conda/etc/profile.d/conda.sh
conda activate NLPA2
export PATH=/conda/envs/NLPA2/bin:$PATH

PYTHON="/conda/envs/NLPA2/bin/python"
WORKING_DIR="$HOME/multihop-rag-pipeline"
LOGFILE="${WORKING_DIR}/all_rankers_run.log"

if [ -f ${LOGFILE} ];
then
  OLD=$(mktemp -d ${LOGFILE}.XXXX)
  mv ${LOGFILE} ${OLD}
fi

echo "Running Stage 1 Evaluations"
${PYTHON} MyRetEval.py 2>&1 | tee -a ${LOGFILE}

