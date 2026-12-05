"""Round 3, R3-A: rescore the fusion candidate pool with a large bi-encoder (mxbai-embed-large-v1).

    python -m reteco.playground.mxbai --config configs/final_r2.yaml --bench 500      # throughput
    python -m reteco.playground.mxbai --config configs/final_r2.yaml --k 100          # encode the pool

The full corpus is NOT encoded. Only the union of the documents in the champion's fusion top K
over all train and dev queries is (K chosen from the measured throughput), plus every train and
dev query. The model is used as its model card specifies: CLS pooling (the sentence-transformers
pooling config of the checkpoint), query prompt "Represent this sentence for searching relevant
passages: ", no document prompt, normalised embeddings, fp16 on MPS, at most 512 tokens.
Queries are cleaned like the dense stage (dense.text.clean_query); documents are their raw
content (cut to 4000 characters before tokenising, more than 512 tokens of text).

Cache: cache/playground3/mxbai/docs_NNNN.npz (ids, fp16 embeddings; resumable shards) and
queries.npz (ids, embeddings, seconds = the batch's encoding time spread over its queries,
counted as latency). Document encoding is document-side work, like a corpus index, and is not
counted as latency. The pipeline (pipeline.rescore_stage) encodes any candidate document that is
not cached yet on the fly and stores it in an extra shard.
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np

from ..data import DOMAINS, REPO_ROOT, load_queries

MODEL = "mixedbread-ai/mxbai-embed-large-v1"
PROMPT = "Represent this sentence for searching relevant passages: "
CACHE = REPO_ROOT / "cache" / "playground3" / "mxbai"
DOC_CHARS = 4000
BATCH = 32
SHARD = 4096


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer(MODEL, device=dev)
    if dev != "cpu":
        m.half()
    m.max_seq_length = 512
    return m


def _encode(model, texts: list[str]) -> np.ndarray:
    return model.encode(texts, batch_size=BATCH, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float16)


def _empty_cache():
    import torch
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


# ------------------------------------------------------------------ document store --
def load_docs() -> tuple[dict[str, int], np.ndarray]:
    """doc id -> row, and the (n, 1024) float32 embedding matrix of every cached shard."""
    ids, embs = [], []
    for p in sorted(CACHE.glob("docs_*.npz")):
        z = np.load(p, allow_pickle=False)
        ids.extend(z["ids"].tolist())
        embs.append(z["emb"])
    if not ids:
        return {}, np.zeros((0, 1024), dtype=np.float32)
    return {d: i for i, d in enumerate(ids)}, np.concatenate(embs).astype(np.float32)


def encode_docs(model, ids: list[str], tag: str = "docs", log=print) -> int:
    """Encode the ids that are not cached yet, longest-first in shards of SHARD (resumable)."""
    from ..analysis_tools.errors import fetch_docs
    CACHE.mkdir(parents=True, exist_ok=True)
    done, _ = load_docs()
    todo = sorted(set(ids) - set(done))
    if not todo:
        return 0
    texts = {d: t[:DOC_CHARS] for d, t in fetch_docs(set(todo)).items()}
    todo.sort(key=lambda d: -len(texts[d]))
    n0 = len(list(CACHE.glob("docs_*.npz")))
    t0 = time.time()
    for k, i in enumerate(range(0, len(todo), SHARD)):
        chunk = todo[i:i + SHARD]
        emb = _encode(model, [texts[d] for d in chunk])
        path = CACHE / f"docs_{n0 + k:04d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array(chunk), emb=emb)
        tmp.rename(path)
        _empty_cache()
        el = time.time() - t0
        n = i + len(chunk)
        log(f"{tag}: {n}/{len(todo)} docs in {el:.0f}s ({n / el:.1f} docs/s, "
            f"eta {(len(todo) - n) / (n / el) / 60:.0f} min)")
    return len(todo)


# -------------------------------------------------------------------- query store --
def query_texts(splits=("train", "dev")) -> dict[str, str]:
    from ..dense.text import clean_query
    return {q.id: PROMPT + clean_query(q.query) for s in splits for d in DOMAINS for q in load_queries(d, s)}


def encode_all_queries(model) -> None:
    texts = query_texts()
    ids = sorted(texts, key=lambda q: len(texts[q]))
    embs, secs = [], []
    for i in range(0, len(ids), BATCH):
        chunk = ids[i:i + BATCH]
        t0 = time.perf_counter()
        embs.append(_encode(model, [texts[q] for q in chunk]))
        secs += [(time.perf_counter() - t0) / len(chunk)] * len(chunk)
    np.savez(CACHE / "queries.npz", ids=np.array(ids), emb=np.concatenate(embs), seconds=np.array(secs))
    print(f"queries: {len(ids)} encoded, {1000 * np.mean(secs):.1f} ms/query", flush=True)


def load_queries_emb() -> dict[str, tuple[np.ndarray, float]]:
    z = np.load(CACHE / "queries.npz", allow_pickle=False)
    return {q: (e.astype(np.float32), float(s)) for q, e, s in zip(z["ids"].tolist(), z["emb"], z["seconds"])}


# --------------------------------------------------------------- candidate pool --
def fusion_candidates(cfg: dict, split: str, k: int) -> dict[str, list[str]]:
    """The champion's fusion top k (with its rewrite lists) for every query of `split`."""
    from ..pipeline import Timer, dense_stage, fusion_stage, rewrite_stage, sparse_stage
    from .harness import preload_shared, save_shared
    cfg.setdefault("components", {})
    shared = preload_shared(cfg, split)
    first = {}
    for stage, fn in (("sparse", sparse_stage), ("dense", dense_stage)):
        key = (stage, tuple(DOMAINS))
        if key not in shared:
            t = Timer()
            args = (cfg, DOMAINS, [split], 1000, t) + ((8,) if stage == "sparse" else ())
            shared[key] = (fn(*args), t)
        first[stage] = shared[key][0][split]
    save_shared(cfg, shared, split)
    extra = rewrite_stage(cfg, DOMAINS, [split], 1000, Timer())[split] if cfg.get("rewrite") else None
    cands = fusion_stage(cfg, first["sparse"], first["dense"], 1000, extra)
    return {q: [d for d, _ in v[:k]] for q, v in cands.items()}


def main(argv=None) -> int:
    from ..pipeline import load_yaml
    ap = argparse.ArgumentParser(prog="python -m reteco.playground.mxbai")
    ap.add_argument("--config", default="configs/final_r2.yaml")
    ap.add_argument("--bench", type=int, default=0, help="time this many pool documents (K 50 pool)")
    ap.add_argument("--k", type=int, default=0, help="encode the union of the fusion top k")
    ap.add_argument("--only", choices=["holdout", "dev", "all"], default="all",
                    help="encode the pool of these queries only (the embeddings do not depend on it)")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config)
    depth = 50 if args.bench else args.k
    pools = {split: fusion_candidates(cfg, split, max(depth, 200)) for split in ("train", "dev")}
    for kk in (50, 100, 200):
        u = {d for c in pools.values() for v in c.values() for d in v[:kk]}
        print(f"pool union K={kk}: {len(u)} docs", flush=True)
    if args.only != "all":
        from .common import part_qids
        keep = part_qids("holdout") if args.only == "holdout" else None
        pools = {"train": {q: v for q, v in pools["train"].items() if q in keep}} if keep else \
            {"dev": pools["dev"]}
        u = {d for c in pools.values() for v in c.values() for d in v[:depth]}
        print(f"pool union K={depth} ({args.only}): {len(u)} docs", flush=True)
    model = load_model()
    if args.bench:
        u = sorted({d for c in pools.values() for v in c.values() for d in v[:depth]})
        sample = random.Random(13).sample(u, args.bench)
        t0 = time.time()
        encode_docs(model, sample, "bench")
        print(f"BENCH {args.bench} docs: {time.time() - t0:.1f}s "
              f"({args.bench / (time.time() - t0):.1f} docs/s, incl. reading the texts)", flush=True)
        return 0
    if not (CACHE / "queries.npz").exists():
        encode_all_queries(model)
    u = sorted({d for c in pools.values() for v in c.values() for d in v[:args.k]})
    encode_docs(model, u, f"K={args.k}")
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
