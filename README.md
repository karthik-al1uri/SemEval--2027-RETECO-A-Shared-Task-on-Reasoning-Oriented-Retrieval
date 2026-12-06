# RETECO Sub-track 1a: Temporal Retrieval

This repository holds a system for Track 1, Sub-track 1a (temporal retrieval) of SemEval-2027 Task 1 (RETECO). Each query is a StackExchange post whose answer depends on time, and the system ranks the documents of the query's domain; scores are nDCG@10 macro-averaged over the 13 domains. The system fuses BM25 with per-domain parameters and a bge-small dense retriever by reciprocal rank fusion, reranks the top 200 with a MiniLM cross-encoder fine-tuned on the training labels, and finishes with a temporal rescorer and near-duplicate demotion. Settings, stages and commands are described in `docs/PIPELINE.md`.

- Task website: https://datascienceuibk.github.io/RETECO/
- Dataset: https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027

## Results

Dev set, from `results/report/main_results.csv` (filled in by `make readme`):

<!-- results:start -->
| System | Dev nDCG@10 | Dev R@100 | Config |
| --- | ---: | ---: | --- |
| Official BM25 baseline | 0.1148 | 0.405 | `configs/bm25.yaml` |
| `final` (main system) | 0.3679 | 0.740 | `configs/final.yaml` |
| `final_r2` (adds LLM query rewriting) | 0.3771 | 0.755 | `configs/final_r2.yaml` |
<!-- results:end -->

Paired significance tests, ablations and per-domain scores are in `results/report/`.

## Repository layout

```
src/reteco/    the package: data loading, BM25, dense retrieval and fusion, cross-encoder reranking,
               temporal rescoring, near-duplicate demotion, evaluation, the end-to-end pipeline
scripts/       model builds (build_finetuned_models.sh, build_rewrites.sh) and result scripts
               (report_data.py, make_facts.py, analysis_*.py)
tests/         pytest suite
configs/       one YAML per system; configs/final.yaml is the main system
results/       report/ holds the result tables and fact sheet; the other CSVs are their inputs and
               analysis outputs; experiments.csv logs every scored run
runs/          TREC run files (top 100 per query) of the selected systems, train and dev
data/          RETECO v1.1 queries, labels and dataset card (document corpora are downloaded)
docs/          method notes; PIPELINE.md describes the system and how to run it
```

## Setup

Python 3.13 is needed for the dense and reranking stages (torch and faiss wheels).

```
python3.13 -m venv .venv-dense
source .venv-dense/bin/activate
pip install -r requirements.txt -r requirements-dense.txt
export PYTHONPATH="$PWD/src"
```

`requirements.txt` alone (any Python 3.10 or newer) is enough for BM25, evaluation and the tests.

## Data, models and caches

The document corpora (`data/**/documents.jsonl`), the indexes and embeddings (`cache/`) and the fine-tuned models (`cache/playground/`) are not included. Download the dataset into `data/`:

```
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir data/
```

The indexes, embeddings and models are rebuilt by the commands below; train data only is used for training.

## Reproduce

```
scripts/build_finetuned_models.sh                         # BM25 indexes, bge-small embeddings, fine-tuned models
python -m reteco.pipeline --config configs/final.yaml     # runs/{train,dev}/final.trec, scored and logged
python -m reteco.evaluate --split dev --no-log runs/dev/final.trec
scripts/build_rewrites.sh                                 # final_r2 only: local query rewrites
python -m reteco.pipeline --config configs/final_r2.yaml  # runs/{train,dev}/final_r2.trec
make report-data facts                                    # results/report/ (needs the dev ablation runs, see docs/PIPELINE.md)
make test                                                 # or: python -m pytest
```

From an empty cache the first step embeds the corpus and builds the indexes before training (several hours on a laptop). `docs/PIPELINE.md` lists every setting, the ablation commands and the expected run-to-run variation.
