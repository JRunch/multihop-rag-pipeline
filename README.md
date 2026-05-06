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

## Results

### Stage 1 — Retrieval

Across all six metrics, the ordering was consistent:

```
bge-reranker-large  >  bge-reranker-base  ≈  bge-large-en-v1.5  ≈  bge-m3  >  llm-embedder
```

- **`bge-reranker-large`** was the best overall, leading every metric — most clearly on `MRR@10`, `Precision@1`, and `Precision@5`, where the larger cross-encoder was much better at pushing the *right* document into the top rank.
- Among the pure dense retrievers, **`bge-large-en-v1.5`** was the strongest on `Hits@10` and `MRR@10`.
- `bge-m3` matched `bge-large-en-v1.5` on most metrics but was slightly behind on precision.
- `llm-embedder` was the weakest across the board.
- The smaller `bge-reranker-base` (paired with `llm-embedder`) gained ~6–18 points over its base retriever on precision-sensitive metrics, confirming the value of reranking even at a small model size.

The top dense retriever (`bge-large-en-v1.5`) and the top reranker (`bge-reranker-large`) were both fed forward to Stage 2 — the first as a high-recall baseline, the second as a high-precision condition — to test whether better retrieval translates to better answers.

### Stage 2 — Generation

#### Generators × `bge-reranker-large` retrieval

| Model                          | Question type     | Precision | Recall | F1   | Exact | Partial |
| ------------------------------ | ----------------- | --------- | ------ | ---- | ----- | ------- |
| **Llama-2-7b-chat-hf**         | inference         | 0.84      | 0.73   | 0.74 | 0.69  | 0.84    |
|                                | comparison        | 0.16      | 0.01   | 0.02 | 0.01  | 0.01    |
|                                | null              | 0.10      | 0.01   | 0.02 | 0.00  | 0.00    |
|                                | temporal          | 0.22      | 0.01   | 0.02 | 0.01  | 0.05    |
|                                | **overall**       | **0.38**  | 0.24   | 0.25 | 0.23  | 0.29    |
| **Qwen2-7B-Instruct**          | inference         | 0.88      | 0.87   | 0.86 | 0.82  | 0.89    |
|                                | comparison        | 0.07      | 0.07   | 0.07 | 0.07  | 0.06    |
|                                | null              | 0.80      | 0.80   | 0.80 | 0.00  | 0.80    |
|                                | temporal          | 0.12      | 0.12   | 0.12 | 0.12  | 0.12    |
|                                | **overall**       | **0.43**  | 0.42   | 0.42 | 0.31  | 0.43    |
| **Mistral-7B-Instruct-v0.3**   | inference         | 0.84      | 0.77   | 0.78 | 0.69  | 0.82    |
|                                | comparison        | 0.19      | 0.10   | 0.10 | 0.10  | 0.10    |
|                                | null              | 0.55      | 0.54   | 0.54 | 0.00  | 0.54    |
|                                | temporal          | 0.16      | 0.14   | 0.14 | 0.14  | 0.14    |
|                                | **overall**       | **0.43**  | 0.38   | 0.38 | 0.29  | 0.39    |
| **Meta-Llama-3-8B-Instruct**   | inference         | 0.77      | 0.78   | 0.77 | 0.73  | 0.78    |
|                                | comparison        | 0.07      | 0.06   | 0.06 | 0.06  | 0.04    |
|                                | null              | 0.38      | 0.38   | 0.38 | 0.00  | 0.38    |
|                                | temporal          | 0.13      | 0.12   | 0.12 | 0.12  | 0.03    |
|                                | **overall**       | **0.34**  | 0.34   | 0.34 | 0.28  | 0.31    |

#### Generators × `bge-large-en-v1.5` retrieval

| Model                          | Question type     | Precision | Recall | F1   | Exact | Partial |
| ------------------------------ | ----------------- | --------- | ------ | ---- | ----- | ------- |
| **Llama-2-7b-chat-hf**         | inference         | 0.82      | 0.70   | 0.71 | 0.66  | 0.81    |
|                                | comparison        | 0.16      | 0.01   | 0.01 | 0.01  | 0.02    |
|                                | null              | 0.10      | 0.02   | 0.03 | 0.00  | 0.01    |
|                                | temporal          | 0.23      | 0.02   | 0.02 | 0.02  | 0.05    |
|                                | **overall**       | **0.38**  | 0.23   | 0.24 | 0.22  | 0.28    |
| **Qwen2-7B-Instruct**          | inference         | 0.86      | 0.85   | 0.85 | 0.81  | 0.87    |
|                                | comparison        | 0.07      | 0.07   | 0.07 | 0.07  | 0.06    |
|                                | null              | 0.82      | 0.82   | 0.82 | 0.00  | 0.82    |
|                                | temporal          | 0.11      | 0.11   | 0.11 | 0.11  | 0.11    |
|                                | **overall**       | **0.42**  | 0.42   | 0.41 | 0.31  | 0.42    |
| **Mistral-7B-Instruct-v0.3**   | inference         | 0.83      | 0.78   | 0.79 | 0.71  | 0.83    |
|                                | comparison        | 0.16      | 0.08   | 0.09 | 0.08  | 0.08    |
|                                | null              | 0.50      | 0.50   | 0.50 | 0.00  | 0.50    |
|                                | temporal          | 0.15      | 0.14   | 0.14 | 0.13  | 0.13    |
|                                | **overall**       | **0.41**  | 0.37   | 0.37 | 0.29  | 0.38    |
| **Meta-Llama-3-8B-Instruct**   | inference         | 0.75      | 0.76   | 0.75 | 0.73  | 0.76    |
|                                | comparison        | 0.07      | 0.05   | 0.05 | 0.05  | 0.04    |
|                                | null              | 0.36      | 0.36   | 0.36 | 0.00  | 0.36    |
|                                | temporal          | 0.11      | 0.11   | 0.11 | 0.11  | 0.04    |
|                                | **overall**       | **0.33**  | 0.33   | 0.33 | 0.27  | 0.31    |

### Key findings

- **Retrieval quality plateaus quickly.** The two retrieval backends — one with reranking, one without — produce nearly identical end-to-end answer scores (Δ overall F1 ≤ 0.01 for every generator). Once the gold passages are anywhere in the top-10, marginal gains in retrieval precision don't propagate to the answer.
- **Generator choice dominates.** Qwen2-7B and Mistral-7B-v0.3 are tied for best overall F1 (~0.40) — both meaningfully ahead of Llama-3-8B and well ahead of Llama-2-7B, despite all four receiving identical context.
- **Llama-2 has a precision/recall split.** It posts respectable precision (0.38) but very low recall (0.24), reflecting a tendency to give short, narrow answers. The other three generators have precision and recall within a point of each other.
- **Inference questions are easy; comparison and temporal questions are hard.** Across all generators, inference F1 sits at ~0.78–0.86 while comparison F1 collapses to ~0.05–0.10. Most comparison/temporal answers are "yes" / "no" or relative-time judgments that the prompt ("the answer is a word or entity") doesn't cue the model toward, and the models struggle with reasoning over multiple documents.
- **Exact match underestimates null-query performance.** The models correctly return "Insufficient Information" on null queries — but with a trailing full stop the prompt didn't request, dropping every model's null-query exact-match to 0.00 while partial-match stays high (e.g. Qwen 0.80–0.82). Output postprocessing or a stricter prompt would close most of this gap.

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
