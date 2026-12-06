"""Plots for report/final-edit/ (vector PDF), drawn only from results/report/facts.json.

    python scripts/make_figures.py       (after scripts/make_facts.py)

Writes report/final-edit/figures/fig{2,3,4,5}_*.pdf. Style: muted palette, thin black frame,
sans-serif 8 pt, sized for the ACL column (3.0 in) or the full text width (6.3 in).

Colour meaning is the same in every figure (and in the TikZ architecture figure):
    blue    first-stage retrieval     orange  reranking
    purple  post-processing           green   query processing
    grey    references (official baseline, y = x, zero lines)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FACTS = json.loads((ROOT / "results" / "report" / "facts.json").read_text())
OUT = ROOT / "report" / "final-edit" / "figures"

BLUE, ORANGE, PURPLE, GREEN, GREY = "#4E79A7", "#F28E2B", "#8E6BB4", "#59A14F", "#9E9E9E"
KIND_COLOR = {"retrieval": BLUE, "reranking": ORANGE, "post": PURPLE, "query": GREEN}
KIND_LABEL = {"retrieval": "retrieval", "reranking": "reranking", "post": "post-processing",
              "query": "query processing"}
COL, FULL = 3.0, 6.3
SYS_LABEL = {"bm25": "BM25 (official)", "sparse_best": "Tuned BM25", "dense_best": "Dense (bge-small)",
             "hybrid_best": "Hybrid (RRF)", "final_v1": "final_v1", "final": "final", "final_r2": "final_r2"}
SYS_COLOR = {"bm25": GREY, "sparse_best": BLUE, "dense_best": BLUE, "hybrid_best": BLUE,
             "final_v1": ORANGE, "final": ORANGE, "final_r2": ORANGE}
ABL_LABEL = {"no_sparse": "sparse retrieval", "no_dense": "dense retrieval",
             "no_ft_qenc": "query-encoder fine-tuning", "no_query_clean": "query cleaning (CE input)",
             "no_rerank": "cross-encoder", "no_interp": "score interpolation", "no_ft_ce": "CE fine-tuning",
             "no_temporal": "temporal rescorer", "no_dedup": "near-duplicate demotion"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": "black",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "lines.linewidth": 1.0, "legend.frameon": False, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def F(key: str) -> float:
    return float(FACTS[key])


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def fig2_progression() -> None:
    systems = ["bm25", "sparse_best", "dense_best", "hybrid_best", "final_v1", "final", "final_r2"]
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    for i, s in enumerate(systems):
        y = len(systems) - 1 - i
        est, lo, hi = F(f"sys.{s}.dev"), F(f"sys.{s}.dev.lo"), F(f"sys.{s}.dev.hi")
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", ms=4, color=SYS_COLOR[s],
                    ecolor=SYS_COLOR[s], elinewidth=1.0, capsize=2)
    ax.axvline(F("sys.bm25.dev"), color=GREY, ls="--", lw=0.8, zorder=0)
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels([SYS_LABEL[s] for s in reversed(systems)])
    ax.set_xlabel("Dev macro nDCG@10 (95% CI)")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(-0.6, len(systems) - 0.4)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="first stage"),
               Line2D([], [], marker="o", ls="", color=ORANGE, ms=4, label="reranked"),
               Line2D([], [], ls="--", color=GREY, lw=0.8, label="official baseline")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3,
              columnspacing=0.9, borderaxespad=0.1)
    save(fig, "fig2_progression.pdf")


def fig3_ablation() -> None:
    variants = ["no_sparse", "no_dense", "no_ft_qenc", "no_query_clean", "no_rerank", "no_interp",
                "no_ft_ce", "no_temporal", "no_dedup"]
    variants.sort(key=lambda v: F(f"abl.final.{v}"))
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    for i, v in enumerate(variants):
        d, lo, hi = F(f"abl.final.{v}"), F(f"abl.final.{v}.lo"), F(f"abl.final.{v}.hi")
        c = KIND_COLOR[FACTS[f"abl.final.{v}.kind"]]
        ax.barh(i, d, height=0.62, color=c, edgecolor="none")
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="none", ecolor="black", elinewidth=0.7, capsize=1.5)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels([ABL_LABEL[v] for v in variants])
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$ dev nDCG@10 when removed (95% CI)")
    kinds = ["retrieval", "query", "reranking", "post"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=KIND_COLOR[k], label=KIND_LABEL[k]) for k in kinds]
    ax.legend(handles=handles, loc="lower left", handlelength=1.0, handletextpad=0.4, borderaxespad=0.2)
    save(fig, "fig3_ablation.pdf")


def fig4_holdout_vs_dev() -> None:
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    lim = 0.09
    ax.plot([-0.01, lim], [-0.01, lim], color=GREY, ls="--", lw=0.8, zorder=0)
    ax.axhline(0, color=GREY, lw=0.5, zorder=0)
    ax.axvline(0, color=GREY, lw=0.5, zorder=0)
    # rounds: holdout gain (243 holdout queries of train) vs dev gain of the kept system
    dev_ci = {"r1": "chain.final_v1.final", "r2": "chain.final.final_r2"}
    for r, label in (("r1", "round 1"), ("r2", "round 2")):
        x, xl, xh = F(f"hold.{r}"), F(f"hold.{r}.lo"), F(f"hold.{r}.hi")
        y, yl, yh = F(dev_ci[r]), F(dev_ci[r] + ".lo"), F(dev_ci[r] + ".hi")
        ax.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt="o", ms=4.5,
                    color=ORANGE, ecolor=ORANGE, elinewidth=0.9, capsize=1.5)
        ax.annotate(f"{label}\nholdout/dev = {F(f'hold.{r}.ratio'):.1f}", (x, y), xytext=(4, -16),
                    textcoords="offset points", fontsize=7)
    ax.set_xlim(-0.01, lim)
    ax.set_ylim(-0.01, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Holdout gain (train, 243 queries)")
    ax.set_ylabel("Dev gain")
    ax.text(0.062, 0.071, "$y = x$", color=GREY, fontsize=7, rotation=45)
    save(fig, "fig4_holdout_vs_dev.pdf")


def fig5_per_domain() -> None:
    doms = sorted({k.split(".")[2] for k in FACTS if k.startswith("dom.n.")},
                  key=lambda d: -int(FACTS[f"dom.n.{d}"]))
    systems = [("bm25", GREY, "BM25 (official)", "o"), ("hybrid_best", BLUE, "Hybrid (RRF)", "o"),
               ("final", ORANGE, "final", "o"), ("final_r2", ORANGE, "final_r2", "D")]
    fig, ax = plt.subplots(figsize=(FULL, 2.4))
    offs = [-0.27, -0.09, 0.09, 0.27]
    for (s, c, lab, mk), off in zip(systems, offs):
        for i, d in enumerate(doms):
            est, lo, hi = F(f"dom.{s}.{d}"), F(f"dom.{s}.{d}.lo"), F(f"dom.{s}.{d}.hi")
            ax.errorbar(i + off, est, yerr=[[est - lo], [hi - est]], fmt=mk, ms=3.2, color=c,
                        mfc="white" if mk == "D" else c, ecolor=c, elinewidth=0.8, capsize=1,
                        label=lab if i == 0 else None)
    ax.set_xticks(range(len(doms)))
    ax.set_xticklabels([f"{d} ({FACTS[f'dom.n.{d}']})" for d in doms], rotation=30, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("Dev nDCG@10 (95% CI)")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.6, len(doms) - 0.4)
    ax.legend(ncol=4, loc="upper left", handletextpad=0.2, columnspacing=1.0, borderaxespad=0.2)
    save(fig, "fig5_per_domain.pdf")


def main() -> None:
    fig2_progression()
    fig3_ablation()
    fig4_holdout_vs_dev()
    fig5_per_domain()


if __name__ == "__main__":
    main()
