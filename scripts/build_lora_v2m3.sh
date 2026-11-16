#!/usr/bin/env bash
# Rebuild the round-4 LoRA adapter for BAAI/bge-reranker-v2-m3 (docs/PLAYGROUND.md, Round 4).
# The adapter lives in the gitignored models/lora_v2m3/ (about 17 MB: LoRA weights + the trained
# classification head); back that folder up to skip the rebuild.
#
#   scripts/build_lora_v2m3.sh            (uses .venv-dense, PYTHON=... to override; needs peft)
#   scripts/build_lora_v2m3.sh --fresh    (deletes the adapter and the resumable training state first)
#
# Recipe (fixed in advance, TRAIN only): a fixed random 40% (seed 13) of the tune_train queries,
# positives from qrels_train, 7 hard negatives per positive from final_r2's fusion top 200 with
# near-copies of gold excluded, listwise softmax over 1 positive + 7 negatives, LoRA rank 16 /
# alpha 32 / dropout 0.1 on the attention query, key, value and output dense layers, the
# classification head trained fully, lr 1e-4 with 10% warmup and linear decay, 1 epoch,
# 4 groups per step, seed 13; frozen base weights in bf16, LoRA and head in fp32, gradient checkpointing.
# About 1 h 30 min on an Apple M4 (16 GB); a stopped run resumes from its last 200-step state.
# Needs the round-1 fine-tuned models (scripts/build_finetuned_models.sh), which the fusion uses.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv-dense/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ "${1:-}" == "--fresh" ]]; then
    rm -rf models/lora_v2m3 cache/playground4/train/lora_v2m3
fi
"$PY" -m reteco.playground.lora_v2m3 train --name lora_v2m3 --frac 0.4 --base-dtype bf16
echo "done; score with: python -m reteco.playground.lora_v2m3 score --qset holdout --k 30 --adapter models/lora_v2m3"
