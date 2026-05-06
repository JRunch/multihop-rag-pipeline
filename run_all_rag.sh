#!/usr/bin/env bash

# Fix default conda environment to NLPA2
source /conda/etc/profile.d/conda.sh
conda activate NLPA2
export PATH=/conda/envs/NLPA2/bin:$PATH

PYTHON="/conda/envs/NLPA2/bin/python"
WORKING_DIR="$HOME/multihop-rag-pipeline"
LOGFILE="${WORKING_DIR}/all_rag_run.log"

if [ -f ${LOGFILE} ];
then
  OLD=$(mktemp -d ${LOGFILE}.XXXX)
  mv ${LOGFILE} ${OLD}
fi

echo "Running All RAG Implementations"

echo "Running RAG A (Llama-2-7b-chat-hf)"
${PYTHON} ragA.py 2>&1 | tee -a ${LOGFILE}

echo "Running RAG B (Qwen2-7B-Instruct)"
${PYTHON} ragB.py 2>&1 | tee -a ${LOGFILE}

echo "Running RAG C (Mistral-7B-Instruct-v0.3)"
${PYTHON} ragC.py 2>&1 | tee -a ${LOGFILE}

echo "Running RAG D (Meta-Llama-3-8B-Instruct)"
${PYTHON} ragD.py 2>&1 | tee -a ${LOGFILE}

echo "Evaluating RAG A (Llama-2-7b-chat-hf)"
${PYTHON} MyRAGEval.py output/RagA.json 2>&1 | tee -a ${LOGFILE}

echo "Evaluating RAG B (Qwen2-7B-Instruct)"
${PYTHON} MyRAGEval.py output/RagB.json 2>&1 | tee -a ${LOGFILE}

echo "Evaluating RAG C (Mistral-7B-Instruct-v0.3)"
${PYTHON} MyRAGEval.py output/RagC.json 2>&1 | tee -a ${LOGFILE}

echo "Evaluating RAG D (Meta-Llama-3-8B-Instruct)"
${PYTHON} MyRAGEval.py output/RagD.json 2>&1 | tee -a ${LOGFILE}



