# Pipelines: `final` and `final_r2`

Reference notes for the two submitted-candidate systems. `final` is the main system; `final_r2` is the round-2 variant (not significantly better on dev, 2.3× slower). Code: `src/reteco/pipeline.py` (`run_pipeline`). History and selection: `docs/PLAYGROUND.md`. Earlier stages: `docs/SPARSE.md`, `docs/DENSE.md`, `docs/RERANK.md`, `docs/TEMPORAL.md`, `docs/ANALYSIS.md`.

## Names

- `final` = `configs/final.yaml` (= `configs/pg_e20.yaml`, logged in round 1 as `playground_final`).
- `final_r2` = `configs/final_r2.yaml` (= `configs/pg2_e6a.yaml` = `configs/playground2_final.yaml`).
- `final_v1` = `configs/final_v1.yaml`: the system before playground round 1. Older `results/analysis_*.csv` files and `docs/ANALYSIS.md` call it "final".
- Runs: `runs/{train,dev}/{final,final_r2}.trec` (top 100, TREC format) with `.meta.json` (description, config, latency per stage).
- System input at prediction time: query `id` and `query` text only. Seed 13 everywhere.

## `final` stages

1. **Sparse retrieval**: BM25, `configs/sparse_best.yaml`.
   - Raw corpus; query cleaning: code, HTML, URLs, signature removed.
   - Per-domain (k1, b) tuned on train (default k1 8.0, b 0.7; k1 3–12, b 0.3–1.0 by domain). Official baseline: k1 0.9, b 0.4.
   - Depth 1000 into the fusion.
2. **Dense retrieval**: `configs/pg_e20_dense.yaml`.
   - Documents: BAAI/bge-small-en-v1.5, fp16, first 512 tokens, exact inner-product search (FAISS flat) per domain. Document vectors are the original bge-small ones (cached).
   - Queries: HTML tags stripped (`reteco.dense.text.clean_query`, in code, not a config key), bge query instruction prefix, up to 512 tokens, encoded by the **fine-tuned query encoder** `cache/playground/qenc/bge_q_all/epoch2` (query tower only, trained against the frozen document vectors).
   - Depth 1000 into the fusion.
3. **Fusion**: weighted RRF, k 10, w_dense 0.4 (w_sparse 0.6), depth 1000.
4. **Cross-encoder**: **fine-tuned MiniLM** `cache/playground/ce/minilm_ft_q128_all/epoch1` (base `cross-encoder/ms-marco-MiniLM-L-6-v2`).
   - Top 200 of the fusion list; fp16; max length 512; query cut to 128 tokens after cleaning (code, HTML, URLs, signature); documents cut to 4000 characters; batch 32.
   - Fine-tuning: tune queries of train (968), qrels_train positives, 7 hard negatives per positive from the first-stage top 200, listwise softmax, epoch 1 of a 2-epoch schedule.
5. **Interpolation**: `a · z(fusion score) + (1 − a) · z(CE logit)` per query over the top 200, a 0.35 (`src/reteco/rerank/interpolate.py`). Ranks 201–1000 stay below in fusion order.
6. **Temporal rescorer**: `configs/rerank_temporal_fit_present.yaml` (`src/reteco/temporal/`).
   - Rule-based year-interval extraction from query and documents; "nowadays / currently / today" in the query maps to 2022–2026.
   - Fit score with tau 25, w_doc 1, center 0, min-max normalisation, weight b 0.1 on top of the input score (a 1.0). Top 100.
   - Dev ablation: removing it changes dev nDCG@10 by +0.0005 (`results/ablation_final.csv`).
7. **Near-duplicate demotion**: `configs/final_dedup_end.yaml`.
   - Word 5-gram shingle Jaccard ≥ 0.85 against a higher-ranked document → moved to the end of the list (skip 0). Output scores are rank-based (100 … 1).

Latency (dev, ms per query, Apple M4, MPS): sparse 4.3, dense 12.9, fusion 1.9, cross-encoder 1063.0, interpolation 0.1, temporal 3.2, dedup 25.5, **total 1110.9**. Document-side work (indexes, embeddings, time extraction) is offline and not counted.

## `final_r2` differences from `final`

- **Fusion**: k 20, w_dense 0.5 (round-1 original values).
- **LLM query rewriting**: Qwen/Qwen2.5-1.5B-Instruct, local on MPS, fp16, greedy; one ≤ 16-word search query per post, from the query text only. Cached in `cache/llm_local/Qwen-Qwen2.5-1.5B-Instruct/query/{train,dev}/<domain>.jsonl`.
- **Two extra first-stage lists** in the RRF, w 0.25 each (relative to w_sparse + w_dense = 1):
  - BM25 (`sparse_best` parameters) over the rewritten query;
  - the fine-tuned query encoder over the rewritten query, against the same document vectors.
- **Second cross-encoder view**: the same fine-tuned MiniLM scores the same top 200 with the rewritten query as the query. The two logits are z-scored per query and averaged (w 0.5), then interpolated as in `final` (a 0.35).
- Everything else as in `final`.

Latency (dev, ms per query): sparse 4.1, dense 11.8, LLM generation 461.5, rewrite lists 7.0, fusion 3.2, cross-encoder 1062.0, second cross-encoder view 1031.6, interpolation 0.1, temporal 3.2, dedup 21.3, **total 2605.8**.

## Models and caches (gitignored)

| what | path | rebuilt by |
| --- | --- | --- |
| BM25 term-count indexes | `cache/sparse/tf/` | the pipeline, on demand |
| bge-small document embeddings | `cache/dense/emb/` | the pipeline, on demand (~2.4 h on an M4) |
| fine-tuned cross-encoder | `cache/playground/ce/minilm_ft_q128_all/epoch1` | `scripts/build_finetuned_models.sh` |
| fine-tuned query encoder | `cache/playground/qenc/bge_q_all/epoch2` | `scripts/build_finetuned_models.sh` |
| Qwen query rewrites (`final_r2` only) | `cache/llm_local/Qwen-Qwen2.5-1.5B-Instruct/query/` | `scripts/build_rewrites.sh` |
| cross-encoder pair scores | `cache/rerank/scores/` | the pipeline, on demand |
| document time extractions | `cache/temporal/` | the pipeline, on demand |

## Environment

- Python 3.13 venv `.venv-dense`: `pip install -r requirements.txt -r requirements-dense.txt` (see `README.md`).
- `export PYTHONPATH="$PWD/src"`. Data v1.1 in `data/track1_tempo/<domain>/`.

## Rebuild the fine-tuned models

```bash
scripts/build_finetuned_models.sh   # ~25 min on an M4 once first-stage caches exist; ~2.5 h more on a fresh clone
#  1/2 python -m reteco.playground.finetune_ce --config configs/final_v1.yaml --name minilm_ft_q128_all \
#        --epochs 2 --stop-after-epoch 1 --n-neg 7 --groups-per-step 4 --max-query-tokens 128 --train-on tune
#  2/2 python -m reteco.playground.finetune_qenc --config configs/pg_e5.yaml --name bge_q_all --epochs 2 --train-on tune
scripts/build_rewrites.sh           # final_r2 only; ~15 min for the 1,730 train + dev queries
```

- Training data is train only: the "tune" part of `configs/playground_split.json` (968 queries, 80% per domain, seed 13). The 243 "holdout" queries were used only to judge.
- A rebuild of the models changed holdout nDCG@10 by −0.0004 (`docs/PLAYGROUND.md`, Rebuild check).

## Reproduce the runs

```bash
source .venv-dense/bin/activate && export PYTHONPATH="$PWD/src"
python -m reteco.pipeline --config configs/final.yaml       # runs/{train,dev}/final.trec, logs to results/experiments.csv
python -m reteco.pipeline --config configs/final_r2.yaml    # runs/{train,dev}/final_r2.trec
python -m reteco.pipeline --config configs/final.yaml --ablation-only      # results/ablation_final.csv
python -m reteco.pipeline --config configs/final_r2.yaml --ablation-only   # results/ablation_final_r2.csv
python -m reteco.evaluate --split dev --no-log runs/dev/final.trec         # score a run without logging
python -m reteco.playground.dev_compare runs/dev/final.trec runs/dev/final_r2.trec   # paired CI / p
PYTHONPATH=src python scripts/report_data.py                # results/report/*.csv
```

## Build the report

```bash
make report-data   # results/report/*.csv (scripts/report_data.py)
make tables        # report/tables/*.tex and config_macros.tex (scripts/make_tables.py)
make report        # report/main.pdf with tectonic (or: cd report && latexmk -pdf main.tex)
make final-edit    # report/final-edit/: fact sheet, intervals, figures, tables, then main.pdf
```

`make final-edit` runs `scripts/make_facts.py` (results/report/facts.json, intervals.csv and report/final-edit/facts.tex), `scripts/make_figures.py` (needs matplotlib, `requirements-report.txt`), `scripts/make_tables.py final-edit` and tectonic. The fact sheet also reads the local dev ablation runs (`python -m reteco.pipeline --config configs/<system>.yaml --ablation-only`) and the playground holdout runs in `runs/train/pg*` (gitignored; regenerate as in `docs/PLAYGROUND.md`).

- `report/main.tex` holds no hand-typed numbers: tables come from `results/report/*.csv`, hyperparameter tables and the figures' numbers from the configs, via `scripts/make_tables.py`.
- Figures are TikZ (`report/figures/*.tex`). Build files and `report/main.pdf` are gitignored.

- Check on 2026-12-05 (after merging the round-3 and round-4 branches): both configs regenerated `runs/{train,dev}/final.trec` and `final_r2.trec` byte for byte from the caches.

## Scores (dev, macro nDCG@10 over 13 domains)

- `final`: 0.3679 (0.3457 without iota), R@100 0.7397. `final_r2`: 0.3771 (0.3520), R@100 0.7551. Official BM25 baseline: 0.1148.
- `final_r2` − `final`: +0.0092, 95% CI [−0.006, +0.024], p = 0.27.
- Train scores of both are in-sample (the fine-tuned models saw 80% of train).
- Full tables: `results/report/`.
