#!/usr/bin/env bash

# script to run all rankers, rerankers, and evaluate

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

echo "Running All Rankers and Rerankers"

echo "Running Ranker A (llm-embedder)"
${PYTHON} rankerA.py 2>&1 | tee -a ${LOGFILE}

echo "Running Ranker B (bge-large-en-v1.5)"
${PYTHON} rankerB.py 2>&1 | tee -a ${LOGFILE}

echo "Running Ranker C (bge-m3)"
${PYTHON} rankerC.py 2>&1 | tee -a ${LOGFILE}

echo "Running Reranker A (llm-embedder + bge-reranker-base)"
${PYTHON} rerankerA.py 2>&1 | tee -a ${LOGFILE}


echo "Running Reranker B (bge-large-en-v1.5 + bge-reranker-large)"
${PYTHON} rerankerB.py 2>&1 | tee -a ${LOGFILE}


echo "Running Stage 1 Evaluations"
${PYTHON} evaluate_stage_1.py 2>&1 | tee -a ${LOGFILE}

