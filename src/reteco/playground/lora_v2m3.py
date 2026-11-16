"""Round 4: bge-reranker-v2-m3 with LoRA, used as a third stage on top of final_r2.

    python -m reteco.playground.lora_v2m3 train --name lora_v2m3 [--max-steps 20] [--frac 0.6]
    python -m reteco.playground.lora_v2m3 bench --n 64                     # scoring throughput
    python -m reteco.playground.lora_v2m3 score --qset tune_val --k 30 [--adapter models/lora_v2m3]

Model: BAAI/bge-reranker-v2-m3 (XLM-RoBERTa large, one-logit sequence-classification head).
LoRA (peft): rank 16, alpha 32, dropout 0.1 on every layer's attention query, key, value and
attention output dense; the classification head (`classifier`) is trained fully; the base
weights are frozen.

Training (TRAIN only, the round-1 recipe, reteco.playground.finetune_ce.build_examples):
tune_train queries, positives from qrels_train, hard negatives from the champion's fusion top
200 minus near-copies of a positive. One group per positive: the positive + 7 negatives
(sampled with seed 13), listwise softmax cross-entropy. Queries cleaned like the champion's
cross-encoder input (code, HTML, URLs, sign-offs dropped) and cut to 128 tokens; documents cut
to 4000 characters and then truncated so the pair fills 512 tokens. lr 1e-4, 10% warmup then
linear decay, 1 epoch, 4 groups per optimizer step (as round-1 E20), AdamW weight decay 0.01,
grad-norm clip 1.0, seed 13. Memory: gradient checkpointing, one group (8 pairs) per forward with
gradient accumulation, MPS cache released every --cache-every steps, resumable state every 200
steps; --base-dtype bf16 keeps the frozen base weights in bf16 (LoRA and head stay fp32). The adapter is saved under models/<name>/ (gitignored, outside cache/).

Third stage: the champion's final run (runs/<split>/final_r2.trec, written by the full
pipeline) is re-ranked within its top K: new = 0.5 z(champion score) + 0.5 z(v2-m3 logit), z =
z-score over the query's top K. Ranks below K keep the champion's order. The champion's final
score is the score in its run file (the near-duplicate stage writes 100, 99, ... by rank).
Scores are cached per (model, query, document) under cache/playground4/scores/; the v2-m3
time per query is added to the champion's latency.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from ..data import DOMAINS, REPO_ROOT, load_queries
from ..runs import read_run, write_run

BASE = "BAAI/bge-reranker-v2-m3"
MODELS = REPO_ROOT / "models"
CACHE = REPO_ROOT / "cache" / "playground4"
CHAMPION = "final_r2"
QUERY_CLEAN = ["code", "html", "urls", "signature"]
MAX_QUERY_TOKENS = 128
MAX_LENGTH = 512
DOC_CHARS = 4000
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.1,
            target_modules=r".*\.attention\.(self\.(query|key|value)|output\.dense)$",
            modules_to_save=["classifier"])


def _tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE)


def prep_query(tok, text: str) -> str:
    from ..sparse.clean import clean_query
    ids = tok(clean_query(text, QUERY_CLEAN), add_special_tokens=False, truncation=True,
              max_length=MAX_QUERY_TOKENS)["input_ids"]
    return tok.decode(ids)


# ---------------------------------------------------------------------------- training --
def train(args) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification

    from ..pipeline import load_yaml
    from ..rerank.cross_encoder import device
    from .common import subsplit_tune
    from .finetune_ce import build_examples

    seed = 13
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = load_yaml(args.config)
    tune_train, tune_val = subsplit_tune()
    if args.train_on == "tune":
        tune_train = tune_train | tune_val
    if args.frac < 1.0:  # fixed random subset of the training queries (seed 13)
        qs = sorted(tune_train)
        tune_train = set(random.Random(seed).sample(qs, int(round(args.frac * len(qs)))))
    ex, docs = build_examples(cfg, tune_train, 200, 0.6)
    docs = {d: t[:DOC_CHARS] for d, t in docs.items()}
    import gc
    gc.collect()

    dev = device()
    tok = _tok()
    for e in ex:
        e["q"] = prep_query(tok, e["query"])
    bdt = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.base_dtype]
    base = AutoModelForSequenceClassification.from_pretrained(BASE, dtype=bdt)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(**LORA))
    for p in model.parameters():  # trained weights (LoRA, classifier) stay fp32 for AdamW
        if p.requires_grad:
            p.data = p.data.float()
    model = model.to(dev)
    model.print_trainable_parameters()
    model.train()

    groups_per_epoch = sum(len(e["pos"]) for e in ex)
    total = math.ceil(groups_per_epoch / args.groups_per_step)
    if args.max_steps:
        total_sched = total
        total = min(total, args.max_steps)
    else:
        total_sched = total
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.1 * total_sched))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total_sched - s) / max(1, total_sched - warm)))
    out_dir = MODELS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = CACHE / "train" / args.name / "resume.pt"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(vars(args), base_model=BASE, lora=LORA, n_queries=len(ex), groups=groups_per_epoch,
                steps=total_sched, query_clean=QUERY_CLEAN, max_query_tokens=MAX_QUERY_TOKENS,
                max_length=MAX_LENGTH, doc_chars=DOC_CHARS, n_neg=7)
    meta.pop("func", None)

    rng = random.Random(seed)
    groups = []
    for e in ex:
        for p in e["pos"]:
            negs = rng.sample(e["neg"], min(7, len(e["neg"])))
            if len(negs) < 7:
                negs += rng.choices(e["neg"], k=7 - len(negs))
            groups.append((e["q"], [p] + negs))
    rng.shuffle(groups)

    step = resume = 0
    if state_path.exists() and not args.max_steps:
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"], strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["torch_rng"])
        resume = st["step"]
        print(f"resuming from step {resume}", flush=True)
    t0, losses = time.time(), []
    for i in range(0, len(groups), args.groups_per_step):
        if step < resume:
            step += 1
            continue
        chunk = groups[i:i + args.groups_per_step]
        step_loss = 0.0
        for q, dl in chunk:  # one group (8 pairs) per forward: gradient accumulation
            enc = tok([q] * len(dl), [docs[d] for d in dl], padding=True, truncation="only_second",
                      max_length=MAX_LENGTH, return_tensors="pt").to(dev)
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=args.amp or args.base_dtype != "fp32"):
                logits = model(**enc).logits[:, 0].float().view(1, -1)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(1, dtype=torch.long, device=dev)) / len(chunk)
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        losses.append(step_loss)
        step += 1
        if dev == "mps" and step % args.cache_every == 0:
            torch.mps.empty_cache()
        if step % 200 == 0 and not args.max_steps:
            torch.save({"model": {k: v for k, v in model.state_dict().items() if "lora_" in k or "classifier" in k},
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "torch_rng": torch.get_rng_state(), "step": step}, state_path)
        if step % args.log_every == 0 or step == total:
            el, done = time.time() - t0, step - resume
            mem = (torch.mps.driver_allocated_memory() / 2 ** 30) if dev == "mps" else 0.0
            print(f"step {step}/{total} loss {np.mean(losses[-args.log_every:]):.4f} "
                  f"({el / done:.2f}s/step, mps {mem:.1f} GB, eta {(total - step) * el / done / 60:.0f} min)",
                  flush=True)
        if step >= total:
            break
    if args.max_steps:
        print(f"smoke test done: {step} steps, {(time.time() - t0) / max(1, step - resume):.2f} s/step, "
              f"full epoch {total_sched} steps", flush=True)
        return 0
    model.save_pretrained(out_dir)
    meta["seconds"] = round(time.time() - t0)
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(f"saved adapter to {out_dir}", flush=True)
    return 0


# ----------------------------------------------------------------------------- scoring --
def load_scorer(adapter: str | None):
    import torch
    from transformers import AutoModelForSequenceClassification

    from ..rerank.cross_encoder import device
    m = AutoModelForSequenceClassification.from_pretrained(BASE, dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(REPO_ROOT / adapter)).merge_and_unload()
    dev = device()
    m = m.to(dev)
    if dev != "cpu":
        m = m.half()
    return m.eval(), _tok(), dev


def model_tag(adapter: str | None) -> str:
    return "zeroshot" if not adapter else Path(adapter).name


def query_texts(split: str) -> dict[str, str]:
    return {q.id: q.query for d in DOMAINS for q in load_queries(d, split)}


def score_queries(cands: dict[str, list[str]], split: str, adapter: str | None, batch: int = 16,
                  log=print) -> dict[str, tuple[dict[str, float], float]]:
    """qid -> ({doc: v2-m3 logit}, seconds) for the given candidates; cached (jsonl per model/split)."""
    import torch

    from ..analysis_tools.errors import fetch_docs
    path = CACHE / "scores" / model_tag(adapter) / f"{split}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    have: dict[str, tuple[dict[str, float], float]] = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            have[r["id"]] = (dict(zip(r["docs"], r["scores"])), r["seconds"])
    todo = [q for q in sorted(cands) if q not in have or any(d not in have[q][0] for d in cands[q])]
    if todo:
        model, tok, dev = load_scorer(adapter)
        texts = query_texts(split)
        dtext = {d: t[:DOC_CHARS] for d, t in fetch_docs({d for q in todo for d in cands[q]}).items()}
        t_all = time.time()
        with open(path, "a", encoding="utf-8") as f:
            for n, q in enumerate(todo, 1):
                qt = prep_query(tok, texts[q])
                dl = cands[q]
                t0 = time.perf_counter()
                out = []
                for i in range(0, len(dl), batch):
                    sub = dl[i:i + batch]
                    enc = tok([qt] * len(sub), [dtext[d] for d in sub], padding=True, truncation="only_second",
                              max_length=MAX_LENGTH, return_tensors="pt").to(dev)
                    with torch.inference_mode():
                        out += model(**enc).logits[:, 0].float().cpu().tolist()
                sec = time.perf_counter() - t0
                have[q] = (dict(zip(dl, out)), sec)
                f.write(json.dumps({"id": q, "docs": dl, "scores": out, "seconds": round(sec, 4)}) + "\n")
                if n % 25 == 0 or n == len(todo):
                    f.flush()
                    if dev == "mps":
                        torch.mps.empty_cache()
                    el = time.time() - t_all
                    log(f"{split} {model_tag(adapter)}: {n}/{len(todo)} queries, {el / n:.2f} s/query, "
                        f"eta {(len(todo) - n) * el / n / 60:.0f} min")
    return {q: have[q] for q in cands}


def zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def third_stage(run: dict[str, dict[str, float]], scores: dict, k: int, w: float = 0.5) -> dict:
    """Re-rank each query's top k by w z(v2-m3) + (1 - w) z(champion); the rest keeps its order."""
    out = {}
    for q, docs in run.items():
        ranked = [d for d, _ in sorted(docs.items(), key=lambda x: -x[1])]
        top, rest = ranked[:k], ranked[k:]
        if q in scores:
            c = zscore(np.array([docs[d] for d in top], dtype=float))
            v = zscore(np.array([scores[q][0][d] for d in top], dtype=float))
            s = (1 - w) * c + w * v
            order = sorted(range(len(top)), key=lambda i: (-s[i], i))
            top = [top[i] for i in order]
        new = top + rest
        out[q] = {d: float(len(new) - i) for i, d in enumerate(new)}
    return out


def champion_run(split: str) -> dict:
    return read_run(REPO_ROOT / "runs" / split / f"{CHAMPION}.trec")


def qset_ids(qset: str) -> tuple[str, set[str] | None]:
    from .common import part_qids, subsplit_tune
    if qset == "dev":
        return "dev", None
    if qset in ("tune_train", "tune_val"):
        return "train", dict(zip(("tune_train", "tune_val"), subsplit_tune()))[qset]
    return "train", part_qids(qset)


def score(args) -> int:
    from .common import fmt, score_set
    split, qids = qset_ids(args.qset)
    run = champion_run(split)
    if qids is not None:
        run = {q: v for q, v in run.items() if q in qids}
    cands = {q: [d for d, _ in sorted(v.items(), key=lambda x: -x[1])[:args.k]] for q, v in run.items()}
    sc = score_queries(cands, split, args.adapter)
    new = third_stage(run, sc, args.k)
    secs = float(np.mean([sc[q][1] for q in run]))
    meta = json.loads((REPO_ROOT / "runs" / split / f"{CHAMPION}.meta.json").read_text())
    champ_ms = meta["latency_ms_per_query"]["total"]
    if args.name:
        path = write_run(new, REPO_ROOT / "runs" / split / f"{args.name}.trec", tag=args.name, depth=100)
        lat = dict(meta["latency_ms_per_query"], v2m3=round(1000 * secs, 1))
        lat["total"] = round(champ_ms + 1000 * secs, 1)
        path.with_suffix(".meta.json").write_text(json.dumps(
            {"champion_run": f"runs/{split}/{CHAMPION}.trec", "adapter": args.adapter, "k": args.k,
             "latency_ms_per_query": lat}, indent=2) + "\n")
    if split == "train":
        keep = set(run)
        print(fmt(score_set(run, keep, f"{args.qset} champion")))
        print(fmt(score_set(new, keep, f"{args.qset} {model_tag(args.adapter)} k{args.k}")))
    print(f"v2-m3 {1000 * secs:.0f} ms/query (K {args.k}); champion {champ_ms:.0f} ms -> "
          f"total {champ_ms + 1000 * secs:.0f} ms/query", flush=True)
    return 0


def bench(args) -> int:
    """Scoring throughput on n random holdout queries' top-50 (not cached)."""
    import torch

    from ..analysis_tools.errors import fetch_docs
    split, qids = qset_ids("holdout")
    run = {q: v for q, v in champion_run(split).items() if q in qids}
    qs = random.Random(13).sample(sorted(run), args.n)
    model, tok, dev = load_scorer(None)
    texts = query_texts(split)
    cands = {q: [d for d, _ in sorted(run[q].items(), key=lambda x: -x[1])[:50]] for q in qs}
    dtext = {d: t[:DOC_CHARS] for d, t in fetch_docs({d for v in cands.values() for d in v}).items()}
    n_pairs, t0 = 0, time.time()
    for q in qs:
        qt = prep_query(tok, texts[q])
        for i in range(0, 50, 16):
            sub = cands[q][i:i + 16]
            enc = tok([qt] * len(sub), [dtext[d] for d in sub], padding=True, truncation="only_second",
                      max_length=MAX_LENGTH, return_tensors="pt").to(dev)
            with torch.inference_mode():
                model(**enc).logits[:, 0].float().cpu()
            n_pairs += len(sub)
    el = time.time() - t0
    rate = n_pairs / el
    print(f"BENCH {n_pairs} pairs in {el:.0f}s: {rate:.1f} pairs/s", flush=True)
    n_q = 243 + 519
    for k in (20, 30, 50):
        print(f"K {k}: holdout+dev {n_q * k / rate / 60:.0f} min, {1000 * k / rate:.0f} ms/query", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m reteco.playground.lora_v2m3")
    sub = ap.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", default="configs/final_r2.yaml")
    t.add_argument("--name", default="lora_v2m3")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--groups-per-step", type=int, default=4)
    t.add_argument("--train-on", default="tune_train", choices=["tune_train", "tune"])
    t.add_argument("--frac", type=float, default=1.0, help="fixed random fraction of the training queries")
    t.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after this many steps")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--cache-every", type=int, default=5, help="release the MPS cache every N steps")
    t.add_argument("--base-dtype", default="fp32", choices=["fp32", "bf16"],
                   help="dtype of the frozen base weights (bf16 implies autocast)")
    t.add_argument("--amp", action="store_true", help="bf16 autocast for the forward pass (weights stay fp32)")
    t.set_defaults(func=train)
    s = sub.add_parser("score")
    s.add_argument("--qset", required=True, choices=["tune_val", "tune_train", "holdout", "dev"])
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--adapter", default=None)
    s.add_argument("--name", default=None, help="write runs/<split>/<name>.trec")
    s.set_defaults(func=score)
    b = sub.add_parser("bench")
    b.add_argument("--n", type=int, default=32)
    b.set_defaults(func=bench)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
