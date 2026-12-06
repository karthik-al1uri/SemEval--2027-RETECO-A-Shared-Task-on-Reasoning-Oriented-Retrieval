"""Fact sheet for the system paper: every number report/main.tex prints.

    PYTHONPATH=src python scripts/make_facts.py

Reads results/report/*.csv, results/playground.csv, results/data_stats.csv,
results/analysis_significance.csv, results/analysis_dedup_final_gold.csv, the configs, the
committed runs (and the local dev ablation and playground runs, see docs/PIPELINE.md), the
queries, and the qrels. Qrels are used only to score existing runs; nothing here produces or
changes a system.

Writes
    results/report/facts.json       key -> value (raw numbers) plus build metadata
    results/report/intervals.csv    every 95% interval and p value
    report/figures/facts.tex     \\F{key} -> formatted value, one macro per fact

Intervals: domain-stratified paired bootstrap over queries (queries resampled within each
domain, macro over domains), 10,000 resamples, seed 13; p values: paired randomization
(sign-flip) test, 10,000 samples, seed 13. Same functions as scripts/analysis_significance.py
and results/report/significance.csv (src/reteco/analysis_tools/significance.py).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_tables import argparse_defaults, build_flags  # noqa: E402

from reteco.analysis_tools.errors import fetch_docs  # noqa: E402
from reteco.analysis_tools.perquery import per_query, run_path  # noqa: E402
from reteco.analysis_tools.significance import bootstrap_ci, macro_diff, randomization_test  # noqa: E402
from reteco.data import DOMAINS, data_dir, load_qrels, load_queries  # noqa: E402
from reteco.playground.common import part_qids  # noqa: E402
from reteco.runs import read_run  # noqa: E402
from reteco.temporal import extract as tx  # noqa: E402

RES = ROOT / "results"
REP = RES / "report"
OUT_TEX = ROOT / "report" / "figures" / "facts.tex"
SYSTEMS = ["bm25", "sparse_best", "dense_best", "hybrid_best", "final_v1", "final", "final_r2"]
ABL_SYSTEMS = ["final_v1", "final", "final_r2"]
YEAR_RE = re.compile(r"(?<![\d.,])(1[0-9]{3}|20[0-2][0-9])(?![\d.,]\d)")   # = scripts/data_stats.py
TAG_RE = re.compile(r"<[^>]+>")

# Numbers that do not come from this repository. Each is printed once, with its source.
EXTERNAL = {
    # Best average nDCG@10 on the TEMPO leaderboard (https://tempo-bench.github.io/leaderboard.html),
    # on TEMPO's own query set, not the RETECO dev split. Supplied by the author; checked on the
    # leaderboard page as summarised by a web search on 2026-12-05.
    "ext.tempo_best": 32.0,
    # Another RETECO participant's self-reported dev nDCG@10. Supplied by the author; not verified.
    "ext.participant": 0.3581,
}

facts: dict[str, float | int | str] = {}
fmt: dict[str, str] = {}
intervals: list[dict] = []


# ---------------------------------------------------------------- formatting

def f4(x: float) -> str:
    return f"{x:.4f}" if x >= 0 or round(x, 4) == 0 else f"$-${abs(x):.4f}"


def s4(x: float) -> str:
    return ("$+$" if x >= 0 or round(x, 4) == 0 else "$-$") + f"{abs(x):.4f}"


def pv(p: float) -> str:
    """Two significant figures; p < 0.001 is shown as "<0.001"."""
    if p < 0.001:
        return "$<$0.001"
    mag = int(np.floor(np.log10(p)))
    digits = max(0, 1 - mag)
    text = f"{p:.{digits}f}"
    if float(text) >= 10 ** (mag + 1):     # e.g. 0.009999 -> 0.0100 -> 0.010
        text = f"{p:.{max(0, digits - 1)}f}"
    return text


def pplain(p: float) -> str:
    """Plain p as in the report tables: < 0.001, 0.006, 0.27."""
    if p < 0.001:
        return r"$<$\,0.001"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def put(key: str, value, text: str | None = None) -> None:
    facts[key] = value
    if text is None:
        if isinstance(value, int):
            text = f"{value:,}"
        elif isinstance(value, float):
            text = f"{value:g}"
        else:
            text = str(value)
    fmt[key] = text


def put_ci(key: str, est: float, lo: float, hi: float, p: float | None = None, signed: bool = False,
           note: str = "") -> None:
    show = s4 if signed else f4
    put(key, est, show(est))
    put(key + ".lo", lo, show(lo))
    put(key + ".hi", hi, show(hi))
    put(key + ".ci", f"[{lo:.4f}, {hi:.4f}]", f"[{show(lo)}, {show(hi)}]")
    if p is not None:
        put(key + ".p", p, pv(p))
        put(key + ".peq", p, "$p<0.001$" if p < 0.001 else f"$p={pv(p)}$")
        put(key + ".pp", p, "$p<0.001$" if p < 0.001 else f"$p={pplain(p)}$")
    intervals.append({"key": key, "estimate": f"{est:.4f}", "ci_low": f"{lo:.4f}", "ci_high": f"{hi:.4f}",
                      "p_randomization": "" if p is None else f"{p:.4f}", "note": note})


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------- per-query scores

def scores(run_name: str, split: str = "dev") -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    rows = per_query(read_run(run_path(run_name, split)), split)
    return ([r["qid"] for r in rows], [r["domain"] for r in rows],
            np.array([r["ndcg@10"] for r in rows]), np.array([r["recall@100"] for r in rows]))


def macro(x: np.ndarray, doms: list[str]) -> float:
    return macro_diff(x, np.zeros_like(x), doms)


def level_ci(x: np.ndarray, doms: list[str]) -> tuple[float, float]:
    return bootstrap_ci(x, np.zeros_like(x), doms)


def diff_stats(b: np.ndarray, a: np.ndarray, doms: list[str]) -> tuple[float, float, float, float]:
    lo, hi = bootstrap_ci(b, a, doms)
    return macro_diff(b, a, doms), lo, hi, randomization_test(b, a, doms)


# ---------------------------------------------------------------- sections

def data_facts() -> None:
    stats = read_csv(RES / "data_stats.csv")
    put("data.domains", len(stats))
    put("data.train", sum(int(r["train_queries"]) for r in stats))
    put("data.dev", sum(int(r["dev_queries"]) for r in stats))
    put("data.queries", facts["data.train"] + facts["data.dev"])
    put("data.docs", sum(int(r["documents"]) for r in stats))
    put("data.docs_m", facts["data.docs"] / 1e6, f"{facts['data.docs'] / 1e6:.2f}M")
    by = {r["domain"]: r for r in stats}
    put("data.iota_dev", int(by["iota"]["dev_queries"]))
    put("data.history_dev", int(by["history"]["dev_queries"]))
    put("data.history_dev_pct", 100 * facts["data.history_dev"] / facts["data.dev"],
        f"{100 * facts['data.history_dev'] / facts['data.dev']:.0f}")
    small = sorted(by, key=lambda d: int(by[d]["dev_queries"]))[:4]
    put("data.small_dev", ", ".join(f"{d} {by[d]['dev_queries']}" for d in small))

    removed = sum(len(json.loads((data_dir() / d / "duplicate_map.json").read_text())) for d in DOMAINS)
    put("data.dups_removed", removed)
    put("data.docs_v10", facts["data.docs"] + removed)
    put("data.dups_pct", 100 * removed / (facts["data.docs"] + removed),
        f"{100 * removed / (facts['data.docs'] + removed):.1f}")

    words = []
    for d in DOMAINS:
        for split in ("train", "dev"):
            words += [len(TAG_RE.sub(" ", q.query).split()) for q in load_queries(d, split)]
    put("data.query_words_median", int(np.median(words)))
    put("data.query_words_max", int(max(words)))

    gold = set()
    for d in DOMAINS:
        for split in ("train", "dev"):
            for docs in load_qrels(d, split).values():
                gold |= {doc for doc, rel in docs.items() if rel > 0}
    text = fetch_docs(gold)
    with_year = sum(bool(YEAR_RE.search(t)) for t in text.values())
    levels = sorted({rel for d in DOMAINS for split in ("train", "dev")
                     for docs in load_qrels(d, split).values() for rel in docs.values()})
    put("data.rel_levels", ", ".join(map(str, levels)))
    put("data.gold_docs", len(gold))
    put("data.gold_year", with_year)
    put("data.gold_year_pct", 100 * with_year / len(gold), f"{100 * with_year / len(gold):.1f}")

    gold_rows = [r for r in read_csv(RES / "analysis_dedup_final_gold.csv") if r["split"] == "train"]
    dd = next(r for r in read_csv(RES / "analysis_dedup_final.csv") if r["split"] == "train")
    put("dup.train_demoted", int(dd["demoted"]))
    put("dup.train_demoted_gold", len(gold_rows))
    put("dup.train_partner_nongold", sum(r["partner_is_gold"] == "0" for r in gold_rows))
    put("dup.train_strict", sum(r["similarity"] == "strict" for r in gold_rows))


def system_facts() -> dict:
    main = {r["system"]: r for r in read_csv(REP / "main_results.csv")}
    per = {}
    for s in SYSTEMS:
        qids, doms, nd, rc = scores(s)
        per[s] = (qids, doms, nd, rc)
    qids0, doms = per[SYSTEMS[0]][0], per[SYSTEMS[0]][1]
    keep = np.array([d != "iota" for d in doms])
    doms_ni = [d for d in doms if d != "iota"]
    base = macro(per["bm25"][2], doms)
    for i, s in enumerate(SYSTEMS):
        assert per[s][0] == qids0
        nd = per[s][2]
        dev = macro(nd, doms)
        assert abs(dev - float(main[s]["dev_ndcg@10"])) < 5e-5, (s, dev)
        lo, hi = level_ci(nd, doms)
        put_ci(f"sys.{s}.dev", dev, lo, hi, note=f"dev macro nDCG@10 of {s}")
        put(f"sys.{s}.train", float(main[s]["train_ndcg@10"]), f"{float(main[s]['train_ndcg@10']):.4f}")
        put(f"sys.{s}.in_sample", main[s]["train_in_sample"])
        put(f"sys.{s}.devni", macro(nd[keep], doms_ni), f"{macro(nd[keep], doms_ni):.4f}")
        put(f"sys.{s}.r100", macro(per[s][3], doms), f"{macro(per[s][3], doms):.3f}")
        put(f"sys.{s}.ratio", dev / base, f"{dev / base:.2f}")
        ms = main[s]["latency_ms_per_query"]
        if ms:
            put(f"sys.{s}.ms", float(ms), f"{float(ms):,.0f}")
        if i > 0:
            prev = SYSTEMS[i - 1]
            d, lo, hi, p = diff_stats(nd, per[prev][2], doms)
            put_ci(f"step.{s}", d, lo, hi, p, signed=True, note=f"{s} minus {prev} (previous row)")
            better = int((nd > per[prev][2]).sum())
            worse = int((nd < per[prev][2]).sum())
            put(f"step.{s}.better", better)
            put(f"step.{s}.worse", worse)

    # the consecutive chain of results/report/significance.csv, recomputed and checked
    for r in read_csv(REP / "significance.csv"):
        a, b = r["system_a"], r["system_b"]
        d, lo, hi, p = diff_stats(per[b][2], per[a][2], doms)
        assert abs(d - float(r["delta"])) < 5e-5 and abs(lo - float(r["ci95_low"])) < 5e-5, (a, b)
        assert abs(p - float(r["p_randomization"])) < 5e-5, (a, b, p)
        key = f"chain.{a}.{b}"
        put_ci(key, d, lo, hi, p, signed=True, note=f"{b} minus {a} (significance.csv chain)")
        dn = macro_diff(per[b][2][keep], per[a][2][keep], doms_ni)
        pn = randomization_test(per[b][2][keep], per[a][2][keep], doms_ni)
        put(key + ".ni", dn, s4(dn))
        put(key + ".ni.p", pn, pv(pn))
        put(key + ".ni.peq", pn, "$p<0.001$" if pn < 0.001 else f"$p={pv(pn)}$")
        put(key + ".better", int(r["n_b_better"]))
        put(key + ".worse", int(r["n_b_worse"]))
        put(key + ".tied", int(r["n_tied"]))
    put("sys.final_r2.slowdown", facts["sys.final_r2.ms"] / facts["sys.final.ms"],
        f"{facts['sys.final_r2.ms'] / facts['sys.final.ms']:.1f}")
    put("sys.final_r2.sec", facts["sys.final_r2.ms"] / 1000, f"{facts['sys.final_r2.ms'] / 1000:.1f}")
    put("sys.final.sec", facts["sys.final.ms"] / 1000, f"{facts['sys.final.ms'] / 1000:.1f}")

    # temporal rescorer on BM25 (docs/TEMPORAL.md), from the committed runs
    _, _, nd_t, _ = scores("bm25+temporal_fit_present")
    d, lo, hi, p = diff_stats(nd_t, per["bm25"][2], doms)
    put_ci("temporal.bm25", d, lo, hi, p, signed=True, note="bm25+temporal_fit_present minus bm25")

    # per-domain intervals for the appendix figure
    for s in ("bm25", "hybrid_best", "final", "final_r2"):
        nd = per[s][2]
        for dom in DOMAINS:
            m = np.array([x == dom for x in doms])
            x = nd[m]
            if len(x) > 1:
                rng = np.random.default_rng(13)
                means = x[rng.integers(0, len(x), size=(10000, len(x)))].mean(axis=1)
                lo, hi = np.quantile(means, [0.025, 0.975])
            else:
                lo = hi = float(x.mean())
            put_ci(f"dom.{s}.{dom}", float(x.mean()), float(lo), float(hi),
                   note=f"{s} dev nDCG@10 on {dom} ({len(x)} queries; query bootstrap)")
            put(f"dom.n.{dom}", int(m.sum()))
    return per


ABL_KIND = {"no_sparse": "retrieval", "no_dense": "retrieval", "no_ft_qenc": "retrieval",
            "no_rewrite_lists": "query", "no_query_clean": "query",
            "no_rerank": "reranking", "no_interp": "reranking", "no_ft_ce": "reranking",
            "no_rewrite_ce": "reranking", "no_temporal": "post", "no_dedup": "post"}


def ablation_facts(per: dict) -> None:
    doms = per["final"][1]
    for s in ABL_SYSTEMS:
        table = {r["variant"]: r for r in read_csv(RES / f"ablation_{s}.csv")}
        full = per[s][2]
        for v, r in table.items():
            if v == "full":
                continue
            qids, _, nd, _ = scores(f"{s}_{v}")
            assert qids == per[s][0]
            d, lo, hi, p = diff_stats(nd, full, doms)
            assert abs(d - float(r["delta_vs_full"])) < 5e-5, (s, v, d)
            put_ci(f"abl.{s}.{v}", d, lo, hi, p, signed=True,
                   note=f"{s} without {r['removed']} minus {s} (dev)")
            put(f"abl.{s}.{v}.gain", -d, s4(-d))
            if s == "final":   # size of the effect, rounded for prose ("costs about 0.10")
                put(f"rd.abl.{v}", abs(d), f"{abs(d):.2f}")
            put(f"abl.{s}.{v}.kind", ABL_KIND.get(v, "other"))


def holdout_facts(per: dict) -> None:
    """Holdout gains of the two kept rounds, with intervals over the 243 holdout queries."""
    log = {r["id"]: r for r in read_csv(RES / "playground.csv")}
    hold = part_qids("holdout")
    put("split.tune", len(part_qids("tune")))
    put("split.holdout", len(hold))
    rounds = {"r1": ("pg_champion0", "pg_e20", "E0", "E20", "final_v1", "final"),
              "r2": ("pg2_e0", "pg2_e6a", "R2-E0", "R2-E6a", "final", "final_r2")}
    for key, (a_run, b_run, a_id, b_id, a_sys, b_sys) in rounds.items():
        qa, da, xa, _ = scores(a_run, "train")
        qb, db, xb, _ = scores(b_run, "train")
        assert qa == qb
        m = np.array([q in hold for q in qa])
        doms = [d for d, k in zip(da, m) if k]
        ha, hb = macro(xa[m], doms), macro(xb[m], doms)
        assert abs(ha - float(log[a_id]["holdout_ndcg@10"])) < 5e-5, (a_id, ha)
        assert abs(hb - float(log[b_id]["holdout_ndcg@10"])) < 5e-5, (b_id, hb)
        d, lo, hi, p = diff_stats(xb[m], xa[m], doms)
        put_ci(f"hold.{key}", d, lo, hi, p, signed=True, note=f"holdout gain of round {key[1]} ({b_id} vs {a_id})")
        put(f"hold.{key}.base", ha, f"{ha:.4f}")
        put(f"hold.{key}.champ", hb, f"{hb:.4f}")
        dev = facts[f"chain.{a_sys}.{b_sys}"]
        put(f"hold.{key}.dev", dev, s4(dev))
        put(f"hold.{key}.ratio", d / dev, f"{d / dev:.1f}")
    # R4-E1: LoRA bge-reranker-v2-m3 third stage, macro vs query-averaged change on holdout
    qa, da, xa, _ = scores("final_r2", "train")
    qb, _, xb, _ = scores("pg4_lora", "train")
    m = np.array([q in hold for q in qa])
    doms = [d for d, k in zip(da, m) if k]
    d, lo, hi, p = diff_stats(xb[m], xa[m], doms)
    assert abs(d - float(log["R4-E1"]["delta_vs_champion"])) < 5e-5, d
    put_ci("neg.lora", d, lo, hi, p, signed=True, note="R4-E1 holdout (macro)")
    diff = xb[m] - xa[m]
    put("neg.lora.micro", float(diff.mean()), s4(float(diff.mean())))
    m_ = re.search(r"fixed (\d+)% of tune_train", log["R4-E1"]["change"])
    put("neg.lora.train_pct", int(m_.group(1)))
    put("neg.lora.better", int((diff > 0).sum()))
    put("neg.lora.worse", int((diff < 0).sum()))

    # every scored experiment against the champion run of its time, on the holdout queries
    exps = {"kept.e1": ("E1", "pg_e1", "pg_champion0"), "neg.e2": ("E2", "pg_e2", "pg_e1"),
            "neg.e4": ("E4", "pg_e4", "pg_e1"), "neg.e9": ("E9", "pg_e9", "pg_e1"),
            "kept.e5": ("E5", "pg_e5", "pg_e1"), "kept.e8": ("E8", "pg_e8", "pg_e5"),
            "kept.e3": ("E3", "pg_e3", "pg_e8"), "neg.e14": ("E14", "pg_e14", "pg_e3"),
            "neg.e19": ("E19", "pg_e19", "pg_e3"), "kept.e20": ("E20", "pg_e20", "pg_e3"),
            "kept.r2e3": ("R2-E3", "pg2_e3", "pg2_e0"), "neg.l12": ("R2-E1", "pg2_e1", "pg2_e3"),
            "neg.neg15": ("R2-E2", "pg2_e2", "pg2_e3"), "kept.r2e4": ("R2-E4", "pg2_e4q", "pg2_e3"),
            "kept.r2e6a": ("R2-E6a", "pg2_e6a", "pg2_e4q"), "neg.r2e6b": ("R2-E6b", "pg2_e6b", "pg2_e6a"),
            "neg.qr": ("R3-B", "pg3_b", "pg3_e0"), "neg.mxbai": ("R3-A", "pg3_a", "pg3_e0"),
            "neg.window": ("R3-D", "pg3_d", "pg3_e0")}
    cache = {}
    for k, (id_, run, champ) in exps.items():
        for r_ in (run, champ):
            if r_ not in cache:
                cache[r_] = scores(r_, "train")
        qa, da, xa, _ = cache[champ]
        qb, _, xb, _ = cache[run]
        assert qa == qb
        m = np.array([q in hold for q in qa])
        doms = [d for d, k_ in zip(da, m) if k_]
        d, lo, hi, p = diff_stats(xb[m], xa[m], doms)
        logged = float(log[id_]["delta_vs_champion"])
        assert abs(d - logged) < 1.5e-4, (id_, d, logged)   # the log rounds both scores first
        if abs(d - logged) >= 5e-5:
            print(f"note: {id_} holdout delta {d:+.4f} (exact) vs {logged:+.4f} logged (rounded inputs)")
        put_ci(k, d, lo, hi, p, signed=True, note=f"{id_} holdout ({run} minus {champ})")
    # HyDE (R2-E6c): rejected at the tune gate (first-stage nDCG@10 on tune), never scored on holdout
    m_ = re.search(r"([\d.]+) vs ([\d.]+)", log["R2-E6c"]["tune_ndcg@10"])
    hyde = float(m_.group(1)) - float(m_.group(2))
    put("neg.hyde_tune", hyde, s4(hyde))
    rows = read_csv(RES / "playground.csv")
    # keep rule fixed in advance (docs/PLAYGROUND.md, Setup); checked against every logged decision
    keep = 0.003
    for r_ in rows:
        if r_["decision"] == "KEPT":
            assert float(r_["delta_vs_champion"]) >= keep, r_["id"]
        elif r_["decision"] == "REJECTED" and r_["delta_vs_champion"].strip()[:1] in "+-" and \
                re.fullmatch(r"[+-]\d+\.\d+", r_["delta_vs_champion"].strip()):
            assert float(r_["delta_vs_champion"]) < keep, r_["id"]
    put("rule.keep", keep, "$+$0.003")
    put("split.holdout_iota", len(part_qids("holdout", ["iota"])))
    put("log.n", sum(r["decision"] in ("KEPT", "REJECTED") for r in rows))
    put("log.kept", sum(r["decision"] == "KEPT" for r in rows))
    put("log.rejected", sum(r["decision"] == "REJECTED" for r in rows))


def type_facts() -> None:
    rows = {r["type"]: r for r in read_csv(REP / "per_temporal_type_dev.csv")}
    types = [t for t in rows if t not in ("anchored", "not_anchored", "all")]
    gains = {t: float(rows[t]["final_ndcg@10"]) - float(rows[t]["final_v1_ndcg@10"]) for t in rows}
    put("type.n", len(types))
    put("type.n_improved", sum(gains[t] > 0 for t in types))
    for t in ("anchored", "not_anchored"):
        put(f"type.{t}.gain", gains[t], s4(gains[t]))


def neardup_facts() -> None:
    import analysis_neardup as an
    put("nd.jaccard", an.JACCARD, f"{an.JACCARD:g}")
    rows = [r for r in read_csv(REP / "neardup_stats.csv") if r["domain"] == "all"]
    for r in rows:
        tag = "pre" if r["stage"] == "before demotion" else "post"
        if r["system"] in ("final", "final_r2", "final_v1"):
            v = 100 * float(r["shingle_share"])
            put(f"nd.{r['system']}.{tag}", v, f"{v:.1f}")
        elif r["system"] == "hybrid_best":
            v = 100 * float(r["shingle_share"])
            put("nd.hybrid", v, f"{v:.1f}")


def config_facts() -> None:
    f1 = yaml.safe_load((ROOT / "configs/final.yaml").read_text())
    f2 = yaml.safe_load((ROOT / "configs/final_r2.yaml").read_text())
    sp = yaml.safe_load((ROOT / f1["sparse"]["config"]).read_text())
    dn = yaml.safe_load((ROOT / f1["dense"]["config"]).read_text())
    tp = yaml.safe_load((ROOT / f1["temporal"]["config"]).read_text())
    dd = yaml.safe_load((ROOT / f1["dedup"]["config"]).read_text())
    k1 = [v["k1"] for v in sp["per_domain"].values()]
    b = [v["b"] for v in sp["per_domain"].values()]
    put("cfg.k1.min", min(k1), f"{min(k1):g}")
    put("cfg.k1.max", max(k1), f"{max(k1):g}")
    put("cfg.b.min", min(b), f"{min(b):g}")
    put("cfg.b.max", max(b), f"{max(b):g}")
    bm = yaml.safe_load((ROOT / "configs/bm25.yaml").read_text())   # official baseline
    put("cfg.k1.base", bm["k1"], f"{bm['k1']:g}")
    put("cfg.b.base", bm["b"], f"{bm['b']:g}")
    put("cfg.depth", f1["fusion"]["depth"])
    put("cfg.rrf.k", f1["fusion"]["k"])
    put("cfg.rrf.w", f1["fusion"]["w_dense"], f"{f1['fusion']['w_dense']:g}")
    put("cfg.rrf.ws", round(1 - f1["fusion"]["w_dense"], 4), f"{1 - f1['fusion']['w_dense']:g}")
    put("cfg.r2.rrf.k", f2["fusion"]["k"])
    put("cfg.r2.rrf.w", f2["fusion"]["w_dense"], f"{f2['fusion']['w_dense']:g}")
    put("cfg.r2.rw.w", f2["rewrite"]["lists"][0]["w"], f"{f2['rewrite']['lists'][0]['w']:g}")
    put("cfg.r2.view.w", f2["rerank"]["rewrite_query"]["w"], f"{f2['rerank']['rewrite_query']['w']:g}")
    put("cfg.ce.depth", f1["rerank"]["depth"])
    put("cfg.ce.qtok", f1["rerank"]["max_query_tokens"])
    put("cfg.ce.chars", f1["rerank"]["doc_chars"])
    put("cfg.ce.maxlen", f1["rerank"]["max_length"])
    put("cfg.interp.a", f1["interpolate"]["a"], f"{f1['interpolate']['a']:g}")
    put("cfg.interp.b", round(1 - f1["interpolate"]["a"], 4), f"{1 - f1['interpolate']['a']:g}")
    put("cfg.dense.doctok", dn["doc_max_tokens"])
    put("cfg.dense.qtok", dn["query_max_tokens"])
    put("cfg.temp.tau", tp["fit"]["tau"], f"{tp['fit']['tau']:g}")
    put("cfg.temp.a", tp["a"], f"{tp['a']:g}")
    put("cfg.temp.b", tp["b"], f"{tp['b']:g}")
    put("cfg.temp.center", tp["fit"]["center"], f"{tp['fit']['center']:g}")
    put("cfg.temp.wdoc", tp["fit"]["w_doc"], f"{tp['fit']['w_doc']:g}")
    put("cfg.temp.present.lo", tx.PRESENT_YEAR - 4, str(tx.PRESENT_YEAR - 4))
    put("cfg.temp.present.hi", tx.PRESENT_YEAR, str(tx.PRESENT_YEAR))
    put("cfg.dedup.thr", dd["threshold"], f"{dd['threshold']:g}")
    from reteco.analysis_tools import dedup as ddm
    put("cfg.dedup.n", ddm.SHINGLE)
    put("cfg.top", 100)     # run depth: top 100 documents per query in every run file
    put("cfg.seed", f1["seed"])
    ce = {**argparse_defaults("src/reteco/playground/finetune_ce.py"), **build_flags("reteco.playground.finetune_ce")}
    qe = {**argparse_defaults("src/reteco/playground/finetune_qenc.py"),
          **build_flags("reteco.playground.finetune_qenc")}
    put("ft.ce.neg", int(ce["--n-neg"]))
    put("ft.ce.negdepth", int(ce["--neg-depth"]))
    put("ft.ce.epochs", int(ce["--stop-after-epoch"]))
    put("ft.qe.epochs", int(qe["--epochs"]))
    put("ft.tune_pct", 80, "80")
    put("ft.hold_pct", 20, "20")
    put("boot.n", 10000, "10,000")


def used_keys() -> set[str]:
    """Facts referenced by report/main.tex and the files it inputs; facts.tex keeps only these
    (facts.json keeps everything)."""
    rep = ROOT / "report"
    texts = [(rep / "main.tex").read_text()] + [f.read_text() for f in (rep / "figures").glob("*.tex")
                                                  if f.name != "facts.tex"]
    return {k for t in texts for k in re.findall(r"\\F\{([^}]+)\}", t)}


def write_outputs() -> None:
    for k, v in EXTERNAL.items():
        put(k, v, f"{v:.1f}" if k == "ext.tempo_best" else f"{v:.4f}")
    head = git("rev-parse", "--short", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", "results", "runs", "configs", "data", "src",
                     ":!results/report/facts.json", ":!results/report/intervals.csv"))   # not our own outputs
    put("meta.date", dt.date.today().isoformat())
    put("meta.commit", head)
    put("meta.inputs_clean", "yes" if not dirty else "no")

    REP.mkdir(parents=True, exist_ok=True)
    (REP / "facts.json").write_text(json.dumps(facts, indent=1, sort_keys=True) + "\n")
    with open(REP / "intervals.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "estimate", "ci_low", "ci_high", "p_randomization", "note"])
        w.writeheader()
        w.writerows(intervals)
    # facts.tex is only written when the paper sources are present (they are kept outside the repo)
    if (ROOT / "report" / "main.tex").exists():
        OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
        lines = ["% generated by scripts/make_facts.py; do not edit. Only the facts report/ uses; all are in results/report/facts.json.",
                 f"% built {facts['meta.date']} from commit {head}" + ("" if not dirty else " (inputs had local changes)"),
                 r"\makeatletter",
                 r"\DeclareRobustCommand{\F}[1]{\ifcsname fact@#1\endcsname\csname fact@#1\endcsname"
                 r"\else\PackageError{facts}{Unknown fact #1}{See results/report/facts.json}\fi}"]
        used = used_keys()
        missing = sorted(used - set(fmt))
        if missing:
            raise SystemExit(f"report uses unknown facts: {missing}")
        for k in sorted(used):
            val = fmt[k].replace("%", r"\%").replace("#", r"\#")
            lines.append(rf"\expandafter\def\csname fact@{k}\endcsname{{{val}}}")
        lines.append(r"\makeatother")
        OUT_TEX.write_text("\n".join(lines) + "\n")
        print("wrote", OUT_TEX)
    else:
        print("report/main.tex not found: skipping facts.tex")
    print(f"wrote {REP / 'facts.json'} ({len(facts)} facts), {REP / 'intervals.csv'} ({len(intervals)} rows)")


def main() -> None:
    data_facts()
    per = system_facts()
    ablation_facts(per)
    holdout_facts(per)
    neardup_facts()
    type_facts()
    config_facts()
    write_outputs()


if __name__ == "__main__":
    main()
