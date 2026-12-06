"""Fill the results table in README.md from results/report/main_results.csv.

    python scripts/readme_results.py        (or: make readme)

Replaces the lines between <!-- results:start --> and <!-- results:end --> in README.md.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SOURCE = ROOT / "results" / "report" / "main_results.csv"
ROWS = [("bm25", "Official BM25 baseline"), ("final", "`final` (main system)"),
        ("final_r2", "`final_r2` (adds LLM query rewriting)")]
START, END = "<!-- results:start -->", "<!-- results:end -->"


def table() -> str:
    with open(SOURCE, newline="") as f:
        by = {r["system"]: r for r in csv.DictReader(f)}
    lines = ["| System | Dev nDCG@10 | Dev R@100 | Config |", "| --- | ---: | ---: | --- |"]
    for key, label in ROWS:
        r = by[key]
        lines.append(f"| {label} | {float(r['dev_ndcg@10']):.4f} | {float(r['dev_recall@100']):.3f} | "
                     f"`{r['config']}` |")
    return "\n".join(lines)


def main() -> None:
    text = README.read_text()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(f"{head}{START}\n{table()}\n{END}{tail}")
    print("updated", README)


if __name__ == "__main__":
    main()
