# Multi-Hop RAG Pipeline

An end-to-end Retrieval-Augmented Generation (RAG) pipeline for multi-hop question answering. The pipeline benchmarks several embedding/retrieval models, cross-encoder rerankers, and instruction-tuned generator LLMs on the [MultiHopRAG](https://github.com/yixuantt/MultiHop-RAG) dataset.

The goal is to measure how each stage of a RAG system — retrieval, reranking, and generation — contributes to end-to-end answer quality on questions that require combining evidence across multiple documents.

## Pipeline

```
        ┌──────────┐     ┌──────────┐     ┌────────────┐
queries │ Stage 1  │ →   │ Stage 1b │ →   │  Stage 2   │ → answers
─────►  │ Retrieve │     │ Rerank   │     │ Generate   │
        │ (top-20) │     │ (top-10) │     │  (LLM)     │
        └──────────┘     └──────────┘     └────────────┘
```

Each stage is swappable — a retriever's top-k output is fed to an optional reranker, then to a generator that produces the final answer conditioned on the retrieved context.

## Models

### Stage 1 — Retrievers (`rankerA/B/C.py`)

| Script     | Model                              |
| ---------- | ---------------------------------- |
| `rankerA`  | `BAAI/llm-embedder`                |
| `rankerB`  | `BAAI/bge-large-en-v1.5`           |
| `rankerC`  | `BAAI/bge-m3`                      |

### Stage 1b — Rerankers (`rerankerA/B.py`)

| Script       | Retriever              | Reranker                      |
| ------------ | ---------------------- | ----------------------------- |
| `rerankerA`  | `llm-embedder`         | `BAAI/bge-reranker-base`      |
| `rerankerB`  | `bge-large-en-v1.5`    | `BAAI/bge-reranker-large`     |

### Stage 2 — Generators (`ragA/B/C/D.py`)

| Script  | Model                                |
| ------- | ------------------------------------ |
| `ragA`  | `meta-llama/Llama-2-7b-chat-hf`      |
| `ragB`  | `Qwen/Qwen2-7B-Instruct`             |
| `ragC`  | `mistralai/Mistral-7B-Instruct-v0.3` |
| `ragD`  | `meta-llama/Meta-Llama-3-8B-Instruct`|

## Evaluation

Two evaluators are included:

- **`MyRetEval.py`** — retrieval metrics: `Hits@4`, `Hits@10`, `MAP@10`, `MRR@10`, `Precision@{1,5,10}`.
- **`MyRAGEval.py`** — generation metrics, computed per `question_type` and overall: `Precision`, `Recall`, `F1`, `Exact Match`, `Partial Match` (token-overlap based).

## Layout

```
.
├── ragA.py / ragB.py / ragC.py / ragD.py        # Stage 2 generators
├── rankerA.py / rankerB.py / rankerC.py         # Stage 1 retrievers
├── rerankerA.py / rerankerB.py                  # Stage 1 + reranker
├── MyRetEval.py                                 # retrieval evaluation
├── MyRAGEval.py                                 # generation evaluation
├── run_all_rankers.sh                           # run every retriever + reranker
├── run_all_rag.sh                               # run every generator + eval
├── run_ret_eval.sh                              # run retrieval eval
├── requirements.txt
├── data/                                        # not tracked — see below
├── output/                                      # not tracked — see below
└── logs/                                        # not tracked
```

## Setup

```bash
# 1. Create environment (Python 3.10, CUDA 12.x recommended for GPU runs)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Get the dataset
#    Download corpus.json + rag.json from the MultiHopRAG repo and place in:
#      data/corpus.json
#      data/rag.json
#    (sample-corpus.json / sample-rag.json can be used with STAGING=True)
```

Some generator models on Hugging Face (Llama-2, Llama-3) are gated. Run `huggingface-cli login` first and request access on the model page.

## Running the pipeline

End-to-end (retrievers → rerankers → generators → eval):

```bash
./run_all_rankers.sh    # produces output/<retriever>.json + output/<reranker>.json
./run_all_rag.sh        # produces output/<generator>.json and runs MyRAGEval
./run_ret_eval.sh       # retrieval metrics across all rankers/rerankers
```

Individual stages can be run on their own:

```bash
python rankerB.py                          # bge-large retrieval
python rerankerB.py                        # bge-large + bge-reranker-large
python ragD.py                             # Llama-3 generation
python MyRAGEval.py output/RagD.json       # evaluate one generator
```

The `STAGING` flag at the top of each script switches between `data/sample-*.json` (fast smoke test) and the full `data/{corpus,rag}.json` (full run, requires a GPU).

## Notes

- **Outputs are gitignored.** Each retrieval/generation JSON is ~34 MB; running the full pipeline produces ~440 MB of outputs. They are reproducible from the scripts above.
- The `output(BGE-large-en-v1.5)/` directory holds generator outputs where the upstream retrieval was the bge-large retriever (vs. the default bge-reranker-large path). Useful for ablating the reranker contribution.
- Expect non-trivial GPU memory: the 7-8B generators run comfortably on a single 24 GB GPU at fp16.
