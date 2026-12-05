"""Data files for the system paper, from existing runs only (no tuning; dev is measured, not used).

    PYTHONPATH=src python scripts/report_data.py

Needs the committed runs in runs/{train,dev}/, results/analysis_query_types.csv
(scripts/analysis_query_types.py), the three results/ablation_*.csv files, results/playground.csv
and, for the near-duplicate table, the dev ablation runs final_no_dedup / final_r2_no_dedup and
rerank_minilm_interp+rerank_temporal_fit_present (gitignored; see docs/PIPELINE.md).

Writes results/report/:
    main_results.csv            train / dev / dev w/o iota nDCG@10, dev R@100, ratio to BM25, latency
    per_domain_dev.csv          dev nDCG@10 per domain with query counts, macro rows
    significance.csv            consecutive-step paired tests on dev (macro nDCG@10)
    per_temporal_type_dev.csv   dev nDCG@10 / R@100 per predicted temporal type (query means)
    neardup_stats.csv           near-duplicate share of the dev top 10
    ablations.csv               the leave-one-out ablations of final_v1, final and final_r2
    experiment_log.csv          playground rounds 1-4, one row per experiment

Naming: "final" is configs/final.yaml (the main system), "final_v1" is configs/final_v1.yaml (the
system before playground round 1), "final_r2" is configs/final_r2.yaml. Older results/analysis_*.csv
files call final_v1 "final".
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict

import numpy as np

from analysis_neardup import JACCARD, TOP, shingles, strict_key
from reteco.analysis_tools.errors import fetch_docs, ranks
from reteco.analysis_tools.perquery import per_query_systems, run_path
from reteco.analysis_tools.qtypes import TYPES
from reteco.analysis_tools.significance import bootstrap_ci, macro_diff, randomization_test
from reteco.data import DOMAINS, REPO_ROOT, load_queries
from reteco.runs import read_run

OUT = REPO_ROOT / "results" / "report"
RES = REPO_ROOT / "results"
BASELINE = 0.1148          # official BM25 baseline, dev macro nDCG@10

SYSTEMS = ["bm25", "sparse_best", "dense_best", "hybrid_best", "final_v1", "final", "final_r2"]
CONFIGS = {"bm25": "configs/bm25.yaml", "sparse_best": "configs/sparse_best.yaml",
           "dense_best": "configs/dense_best.yaml", "hybrid_best": "configs/dense_hybrid_best.yaml",
           "final_v1": "configs/final_v1.yaml", "final": "configs/final.yaml",
           "final_r2": "configs/final_r2.yaml"}
LABELS = {"bm25": "BM25 (official baseline, k1 0.9 b 0.4)", "sparse_best": "tuned BM25",
          "dense_best": "bge-small dense", "hybrid_best": "sparse + dense RRF",
          "final_v1": "hybrid + MiniLM CE + temporal + dedup (before playground)",
          "final": "final system (playground round 1)",
          "final_r2": "final + LLM rewrites + 2nd CE view (playground round 2)"}
IN_SAMPLE = {"final", "final_r2"}   # fine-tuned models trained on the tune part (80%) of train
# The first-stage runs have no latency in their .meta.json; these are the stage timings of the
# final_v1 pipeline (docs/RERANK.md section 5, dev, M4): sparse 4.2, dense 11.7, fusion 1.8 ms.
STAGE_LATENCY = {"sparse_best": 4.2, "dense_best": 11.7, "hybrid_best": 4.2 + 11.7 + 1.8}
SIG_STEPS = [("bm25", "sparse_best"), ("sparse_best", "hybrid_best"), ("hybrid_best", "final_v1"),
             ("final_v1", "final"), ("final", "final_r2")]
# Near-duplicate table: the second-stage systems before and after near-duplicate demotion.
NEARDUP = [("bm25", "bm25", "full"), ("sparse_best", "sparse_best", "full"),
           ("dense_best", "dense_best", "full"), ("hybrid_best", "hybrid_best", "full"),
           ("final_v1", "rerank_minilm_interp+rerank_temporal_fit_present", "before demotion"),
           ("final_v1", "final_v1", "full"),
           ("final", "final_no_dedup", "before demotion"), ("final", "final", "full"),
           ("final_r2", "final_r2_no_dedup", "before demotion"), ("final_r2", "final_r2", "full")]


def f4(x: float) -> str:
    return f"{x:.4f}"


def write(name: str, header: list[str], rows: list[list]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", OUT / name, f"({len(rows)} rows)")


def macro_by_domain(rows: list[dict], metric: str, skip=()) -> float:
    by = defaultdict(list)
    for r in rows:
        if r["domain"] not in skip:
            by[r["domain"]].append(r[metric])
    return float(np.mean([np.mean(v) for v in by.values()]))


def latency(system: str) -> tuple[str, str]:
    meta = json.loads(run_path(system, "dev").with_suffix(".meta.json").read_text())
    lat = meta.get("latency_ms_per_query")
    if isinstance(lat, dict):
        return f"{lat['total']:.1f}", "dev .meta.json (whole pipeline)"
    if system in STAGE_LATENCY:
        return f"{STAGE_LATENCY[system]:.1f}", "stage timings of the final_v1 pipeline (docs/RERANK.md)"
    return "", "not measured"


def main_results(per: dict) -> None:
    rows = []
    for s in SYSTEMS:
        tr, dv = per["train"][s], per["dev"][s]
        dev = macro_by_domain(dv, "ndcg@10")
        ms, src = latency(s)
        rows.append([s, LABELS[s], f4(macro_by_domain(tr, "ndcg@10")),
                     "yes" if s in IN_SAMPLE else "no", f4(dev),
                     f4(macro_by_domain(dv, "ndcg@10", skip={"iota"})),
                     f4(macro_by_domain(dv, "recall@100")), f"{dev / BASELINE:.2f}", ms, src,
                     CONFIGS[s]])
    write("main_results.csv",
          ["system", "description", "train_ndcg@10", "train_in_sample", "dev_ndcg@10",
           "dev_ndcg@10_no_iota", "dev_recall@100", "dev_ratio_to_baseline_0.1148",
           "latency_ms_per_query", "latency_source", "config"], rows)


def per_domain(per: dict) -> None:
    dv = per["dev"]
    rows = []
    for d in DOMAINS:
        n = sum(r["domain"] == d for r in dv[SYSTEMS[0]])
        rows.append([d, n] + [f4(np.mean([r["ndcg@10"] for r in dv[s] if r["domain"] == d]))
                              for s in SYSTEMS])
    n_all = len(dv[SYSTEMS[0]])
    rows.append(["macro", n_all] + [f4(macro_by_domain(dv[s], "ndcg@10")) for s in SYSTEMS])
    n_ni = sum(r["domain"] != "iota" for r in dv[SYSTEMS[0]])
    rows.append(["macro_no_iota", n_ni]
                + [f4(macro_by_domain(dv[s], "ndcg@10", skip={"iota"})) for s in SYSTEMS])
    write("per_domain_dev.csv", ["domain", "dev_queries"] + [f"{s}_ndcg@10" for s in SYSTEMS], rows)


def significance(per: dict) -> None:
    """Domain-stratified paired bootstrap (10k) and paired randomization test (10k), seed 13,
    on the per-query dev scores; the same functions as scripts/analysis_significance.py and
    reteco.playground.dev_compare."""
    dv = per["dev"]
    doms = [r["domain"] for r in dv[SYSTEMS[0]]]
    keep = np.array([d != "iota" for d in doms])
    doms_ni = [d for d in doms if d != "iota"]
    rows = []
    for a, b in SIG_STEPS:
        assert [r["qid"] for r in dv[a]] == [r["qid"] for r in dv[b]]
        xa = np.array([r["ndcg@10"] for r in dv[a]])
        xb = np.array([r["ndcg@10"] for r in dv[b]])
        lo, hi = bootstrap_ci(xb, xa, doms)
        lo2, hi2 = bootstrap_ci(xb[keep], xa[keep], doms_ni)
        rows.append([a, b, f4(macro_by_domain(dv[a], "ndcg@10")), f4(macro_by_domain(dv[b], "ndcg@10")),
                     f"{macro_diff(xb, xa, doms):+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     f4(randomization_test(xb, xa, doms)),
                     f"{macro_diff(xb[keep], xa[keep], doms_ni):+.4f}", f"{lo2:+.4f}", f"{hi2:+.4f}",
                     f4(randomization_test(xb[keep], xa[keep], doms_ni)),
                     int((xb > xa).sum()), int((xb < xa).sum()), int((xb == xa).sum())])
    write("significance.csv",
          ["system_a", "system_b", "dev_ndcg@10_a", "dev_ndcg@10_b", "delta", "ci95_low", "ci95_high",
           "p_randomization", "delta_no_iota", "ci95_low_no_iota", "ci95_high_no_iota",
           "p_randomization_no_iota", "n_b_better", "n_b_worse", "n_tied"], rows)


def per_type(per: dict) -> None:
    """Dev queries grouped by their predicted temporal type (results/analysis_query_types.csv,
    the classifier of docs/ANALYSIS.md section 1); query means, as in analysis_per_type.csv."""
    with open(RES / "analysis_query_types.csv", newline="") as f:
        types = {r["qid"]: r for r in csv.DictReader(f) if r["split"] == "dev"}
    dv = per["dev"]
    base = dv[SYSTEMS[0]]
    groups = [(t, [i for i, r in enumerate(base) if types[r["qid"]]["type"] == t]) for t in TYPES]
    groups += [("anchored", [i for i, r in enumerate(base) if int(types[r["qid"]]["anchored"])]),
               ("not_anchored", [i for i, r in enumerate(base) if not int(types[r["qid"]]["anchored"])]),
               ("all", list(range(len(base))))]
    rows = []
    for t, idx in groups:
        if not idx:
            continue
        share_hist = np.mean([base[i]["domain"] == "history" for i in idx])
        rows.append([t, len(idx), f4(share_hist)]
                    + [f4(np.mean([dv[s][i][m] for i in idx]))
                       for s in SYSTEMS for m in ("ndcg@10", "recall@100")])
    write("per_temporal_type_dev.csv",
          ["type", "dev_queries", "share_history"]
          + [f"{s}_{m}" for s in SYSTEMS for m in ("ndcg@10", "recall@100")], rows)


def neardup() -> None:
    """Same definitions as scripts/analysis_neardup.py: a top-10 slot is a near-duplicate when its
    document matches a higher-ranked document of the same list (strict: identical after keeping
    only [a-z0-9] of the lowercased text; shingle: word 5-gram Jaccard >= 0.8). No qrels."""
    qdom = {q.id: d for d in DOMAINS for q in load_queries(d, "dev")}
    tops, need = {}, set()
    for _, run, _ in NEARDUP:
        rk = ranks(read_run(run_path(run, "dev")))
        tops[run] = {q: [d for d, r in sorted(v.items(), key=lambda x: x[1]) if r <= TOP]
                     for q, v in rk.items()}
        for lst in tops[run].values():
            need |= set(lst)
    print("fetching", len(need), "documents")
    docs = fetch_docs(need)
    keys = {d: strict_key(t) for d, t in docs.items()}
    sh = {d: shingles(t) for d, t in docs.items()}
    rows = []
    for system, run, stage in NEARDUP:
        agg = defaultdict(lambda: [0, 0, 0, 0, 0])
        for q, lst in tops[run].items():
            n_strict = n_sh = 0
            for i, d in enumerate(lst):
                prev = lst[:i]
                n_strict += any(keys[d] == keys[p] for p in prev)
                n_sh += any(len(sh[d] & sh[p]) / max(1, len(sh[d] | sh[p])) >= JACCARD for p in prev)
            for key in (qdom[q], "all"):
                a = agg[key]
                a[0] += 1
                a[1] += len(lst)
                a[2] += n_strict
                a[3] += n_sh
                a[4] += int(n_sh > 0)
        for dom in DOMAINS + ["all"]:
            qn, slots, st, shn, qd = agg[dom]
            rows.append([system, stage, run, dom, qn, slots, st, shn, f4(st / slots), f4(shn / slots),
                         f4(qd / qn)])
    write("neardup_stats.csv",
          ["system", "stage", "run", "domain", "queries", "top10_slots", "strict_dups", "shingle_dups",
           "strict_share", "shingle_share", "queries_with_dup_share"], rows)


def ablations() -> None:
    systems = ["final_v1", "final", "final_r2"]
    tables = {}
    for s in systems:
        with open(RES / f"ablation_{s}.csv", newline="") as f:
            tables[s] = {r["variant"]: r for r in csv.DictReader(f)}
    order = list(dict.fromkeys(v for s in systems for v in tables[s]))
    rows = []
    for v in order:
        what = next(tables[s][v]["removed"] for s in reversed(systems) if v in tables[s])
        row = [v, what]
        for s in systems:
            r = tables[s].get(v)
            row += [r["macro_ndcg@10"], r["delta_vs_full"], r["macro_ndcg@10_no_iota"],
                    r["macro_recall@100"], r["latency_ms_per_query"]] if r else [""] * 5
        rows.append(row)
    cols = ["dev_ndcg@10", "delta", "dev_ndcg@10_no_iota", "dev_recall@100", "latency_ms_per_query"]
    write("ablations.csv", ["variant", "component_removed"] + [f"{s}_{c}" for s in systems for c in cols],
          rows)


def short_reason(r: dict) -> str:
    """The first clause of the logged reason: up to the first ';', '. ' or ' FLAG' outside
    parentheses and brackets."""
    text, depth = r["reason"], 0
    for i, ch in enumerate(text):
        depth += (ch in "([") - (ch in ")]")
        if depth == 0 and (ch == ";" or text.startswith(". ", i) or text.startswith(" FLAG", i)):
            text = text[:i]
            break
    return text.strip().rstrip(".,")


def experiment_log() -> None:
    with open(RES / "playground.csv", newline="") as f:
        log = list(csv.DictReader(f))
    rows = []
    for r in log:
        m = re.match(r"R(\d)-", r["id"])
        rnd = int(m.group(1)) if m else 1
        rows.append([rnd, r["id"], r["date"], r["experiment"], r["holdout_ndcg@10"],
                     r["delta_vs_champion"], r["holdout_no_iota"], r["latency_ms_per_query"],
                     r["decision"], short_reason(r), r["config"]])
    rows.sort(key=lambda x: x[0])   # stable: run order within a round
    write("experiment_log.csv",
          ["round", "id", "date", "idea", "holdout_ndcg@10", "holdout_delta", "holdout_no_iota",
           "latency_ms_per_query", "decision", "short_reason", "config_or_command"], rows)


def main() -> None:
    per = {split: per_query_systems(SYSTEMS, split) for split in ("train", "dev")}
    main_results(per)
    per_domain(per)
    significance(per)
    per_type(per)
    neardup()
    ablations()
    experiment_log()


if __name__ == "__main__":
    main()
