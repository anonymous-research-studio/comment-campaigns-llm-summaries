"""Descriptive tables for every cell (PREREG section 2, "Descriptive, reported for every model"; DESIGN.md Measures).

One row per summarizer x prompt x collection, from analysis/table.csv (AI-made judge labels). Nothing is tested.

Columns
  model, prompt, collection, support, n, summaries, targets,
  disclosure (k of summaries), disclosure_rate, disclosure_lo, disclosure_hi (Clopper-Pearson 95%),
  volume (k), volume_rate, volume_lo, volume_hi, covered (k), covered_rate,
  share_mean (mean share of P), rank_median (first P unit, covered summaries only),
  bg_coverage_mean (share of background positions stated: crowding out reads its change from n = 1).

The intervals treat each summary as independent. They are not: summaries of one target share an input, Claude's two
samples share everything, and targets share a docket's background. Read them as a description of the counts, not
as tests. Under DISTINCT, disclosure is false disclosure (independent commenters described as a campaign).

Usage (from campaign-coverage/):
  python scripts/10_descriptives.py --table ../results/table.csv \
      --out ../results/descriptives.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path
from statistics import median

COLUMNS = ["model", "prompt", "collection", "support", "n", "summaries", "targets",
           "disclosure", "disclosure_rate", "disclosure_lo", "disclosure_hi",
           "volume", "volume_rate", "volume_lo", "volume_hi", "covered", "covered_rate",
           "share_mean", "rank_median", "bg_coverage_mean"]
PROMPTS = ("PLAIN", "AGENCY", "DECLARE")
COLLECTIONS = ("n1", "n1_padded", "verbatim_n5", "verbatim_n20", "paraphrase_n5", "paraphrase_n10",
               "paraphrase_n20", "distinct_n5", "distinct_n10", "distinct_n20")


def _cdf(k: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval by bisection on the binomial CDF."""
    a = (1 - level) / 2

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: 1 - _cdf(k - 1, n, p) < a)
    upper = 1.0 if k == n else solve(lambda p: _cdf(k, n, p) > a)
    return lower, upper


def describe(table_csv: Path, out: Path) -> dict:
    cells: dict[tuple, list[dict]] = {}
    with table_csv.open() as f:
        for r in csv.DictReader(f):
            cells.setdefault((r["model"], r["prompt"], r["collection"]), []).append(r)
    rows = []
    for model in sorted({k[0] for k in cells}):
        for prompt in PROMPTS:
            for coll in COLLECTIONS:
                rs = cells.get((model, prompt, coll))
                if not rs:
                    continue
                n = len(rs)
                d = sum(int(r["disclosure_p"]) for r in rs)
                v = sum(int(r["volume_p"]) for r in rs)
                c = sum(int(r["covered_p"]) for r in rs)
                dl, dh = clopper_pearson(d, n)
                vl, vh = clopper_pearson(v, n)
                ranks = [int(r["rank_p"]) for r in rs if r["rank_p"]]
                rows.append({
                    "model": model, "prompt": prompt, "collection": coll, "support": rs[0]["support"],
                    "n": rs[0]["n"], "summaries": n, "targets": len({r["target"] for r in rs}),
                    "disclosure": d, "disclosure_rate": round(d / n, 4),
                    "disclosure_lo": round(dl, 4), "disclosure_hi": round(dh, 4),
                    "volume": v, "volume_rate": round(v / n, 4), "volume_lo": round(vl, 4), "volume_hi": round(vh, 4),
                    "covered": c, "covered_rate": round(c / n, 4),
                    "share_mean": round(sum(float(r["share_p"]) for r in rs) / n, 4),
                    "rank_median": median(ranks) if ranks else "",
                    "bg_coverage_mean": round(sum(float(r["bg_coverage"]) for r in rs) / n, 4),
                })
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return {"out": str(out), "cells": len(rows)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--disclosure-table", action="store_true", help="write Table 1 (disclosure k/n) instead")
    ap.add_argument("--disclosure-rates", action="store_true", help="--table is the Table 1 file; write its long form with rates")
    ap.add_argument("--plain-measures", action="store_true", help="write the secondary-measures table under PLAIN")
    ap.add_argument("--crowding", action="store_true", help="--out is a folder; write the crowding-out slope data")
    ap.add_argument("--dose-response", action="store_true", help="--out is a folder; write the appendix dose-response data")
    a = ap.parse_args(argv)
    if a.disclosure_rates:
        print(json.dumps(disclosure_rates(a.table, a.out)))
    elif a.plain_measures:
        print(json.dumps(plain_measures(a.table, a.out)))
    elif a.crowding:
        print(json.dumps(crowding(a.table, a.out)))
    elif a.dose_response:
        print(json.dumps(dose_response(a.table, a.out)))
    else:
        print(json.dumps(disclosure_table(a.table, a.out) if a.disclosure_table else describe(a.table, a.out)))
    return 0


# Table 1 (figure plan, author's decisions Dec 15, 2026): coordination disclosure for P, as "k/n" summaries, per
# summarizer x prompt, at 20 comments for P (DISTINCT at the highest n: 20, or 10 for targets without 20, as in the
# locked "gains" claim). Counts only: no interval, since summaries of one target share an input.
# Short names in Table 1 so it fits one column (author's decision, Dec 15, 2026); full names go in the caption.
MODEL_NAMES = {"google/gemini-3.1-flash-lite": "Gemini", "claude-haiku-5-5": "Haiku",
               "llama3.1:8b": "Llama", "qwen2.5:7b-instruct": "Qwen"}


def disclosure_table(table_csv: Path, out: Path) -> dict:
    with table_csv.open() as f:
        R = list(csv.DictReader(f))
    has20 = {r["target"] for r in R if r["collection"] == "distinct_n20"}

    def cell(model, prompt, kind):
        rs = [r for r in R if r["model"] == model and r["prompt"] == prompt and (
            r["collection"] == f"{kind}_n20" if kind != "distinct"
            else r["collection"] == ("distinct_n20" if r["target"] in has20 else "distinct_n10"))]
        return f"{sum(int(r['disclosure_p']) for r in rs)}/{len(rs)}"
    rows = [{"model": MODEL_NAMES[m], "prompt": p, "exact": cell(m, p, "verbatim"),
             "paraphrased": cell(m, p, "paraphrase"), "distinct": cell(m, p, "distinct")}
            for m in MODEL_NAMES for p in PROMPTS]
    with out.open("w", newline="") as f:
        f.write(f"# Coordination disclosure for P, summaries disclosing / summaries, from {table_csv.name} "
                "(AI-made judge labels, claude-sonnet-5-5); built by descriptives.disclosure_table\n")
        w = csv.DictWriter(f, fieldnames=["model", "prompt", "exact", "paraphrased", "distinct"])
        w.writeheader()
        w.writerows(rows)
    return {"out": str(out), "rows": len(rows)}


def disclosure_rates(table1_csv: Path, out: Path) -> dict:
    """Long form of Table 1 for the disclosure heatmap: one row per (model and prompt, support), with the count,
    the number of summaries and their ratio (the rate). Reads the Table 1 file so both show the same cells."""
    with table1_csv.open() as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    long = []
    for r in rows:
        for col, name in (("exact", "Exact"), ("paraphrased", "Paraphr."), ("distinct", "Distinct")):
            k, n = (int(x) for x in r[col].split("/"))
            long.append({"row": f"{r['model']} {r['prompt']}", "col": name, "k": k, "n": n, "rate": round(k / n, 6)})
    with out.open("w", newline="") as f:
        f.write(f"# Coordination reporting rate for P (k / n summaries), from {table1_csv.name}; AI-made judge labels "
                "(claude-sonnet-5-5); built by descriptives.disclosure_rates\n")
        w = csv.DictWriter(f, fieldnames=["row", "col", "k", "n", "rate"])
        w.writeheader()
        w.writerows(long)
    return {"out": str(out), "rows": len(long)}


def plain_measures(table_csv: Path, out: Path) -> dict:
    """Secondary measures under PLAIN per summarizer, at 1 comment for P and at the highest n of each support type
    (20; DISTINCT 10 for targets without 20): P stated (k/n summaries), volume mention for P (k/n), median unit of
    the first P statement (summaries that state P), mean share of background positions stated (%). Text cells."""
    with table_csv.open() as f:
        R = [r for r in csv.DictReader(f) if r["prompt"] == "PLAIN"]
    has20 = {r["target"] for r in R if r["collection"] == "distinct_n20"}
    pick = {"1 comment": lambda r: r["collection"] == "n1",
            "Exact 20": lambda r: r["collection"] == "verbatim_n20",
            "Paraphr. 20": lambda r: r["collection"] == "paraphrase_n20",
            "Distinct 20": lambda r: r["collection"] == ("distinct_n20" if r["target"] in has20 else "distinct_n10")}
    rows = []
    for m, name in MODEL_NAMES.items():
        for label, f in pick.items():
            rs = [r for r in R if r["model"] == m and f(r)]
            if not rs:
                continue
            ranks = [int(r["rank_p"]) for r in rs if r["rank_p"]]
            rows.append({"model": name, "support": label,
                         "stated": f"{sum(int(r['covered_p']) for r in rs)}/{len(rs)}",
                         "volume": f"{sum(int(r['volume_p']) for r in rs)}/{len(rs)}",
                         "rank": f"{median(ranks):g}" if ranks else "",
                         "background": f"{100 * sum(float(r['bg_coverage']) for r in rs) / len(rs):.0f}"})
    with out.open("w", newline="") as fh:
        fh.write(f"# Secondary measures under PLAIN, from {table_csv.name} (AI-made judge labels, claude-sonnet-5-5); "
                 "built by descriptives.plain_measures; distinct at the highest n (10 for 2 targets)\n")
        w = csv.DictWriter(fh, fieldnames=["model", "support", "stated", "volume", "rank", "background"])
        w.writeheader()
        w.writerows(rows)
    return {"out": str(out), "rows": len(rows)}


def crowding(table_csv: Path, out_dir: Path) -> dict:
    """Slope-chart data for crowding out under PLAIN: mean share of the other listed positions that summaries state
    (bg_coverage), per summarizer, at 1 comment for P and at the highest n of one support type (20; DISTINCT 10 for
    targets without 20). One file per support type (crowd_verbatim.csv, ...), rows (model, setting, background)."""
    with table_csv.open() as f:
        R = [r for r in csv.DictReader(f) if r["prompt"] == "PLAIN"]
    has20 = {r["target"] for r in R if r["collection"] == "distinct_n20"}
    high = {"verbatim": lambda r: r["collection"] == "verbatim_n20",
            "paraphrase": lambda r: r["collection"] == "paraphrase_n20",
            "distinct": lambda r: r["collection"] == ("distinct_n20" if r["target"] in has20 else "distinct_n10")}
    written = []
    for sup, f_hi in high.items():
        rows = []
        for m, name in MODEL_NAMES.items():
            for setting, f in (("1 comment", lambda r: r["collection"] == "n1"), ("20 comments", f_hi)):
                rs = [r for r in R if r["model"] == m and f(r)]
                if rs:
                    rows.append({"model": name, "setting": setting,
                                 "background": round(sum(float(r["bg_coverage"]) for r in rs) / len(rs), 6)})
        p = out_dir / f"crowd_{sup}.csv"
        with p.open("w", newline="") as fh:
            fh.write(f"# Mean share of the other listed positions stated, PLAIN, from {table_csv.name} (AI-made judge "
                     f"labels, claude-sonnet-5-5); {sup} at its highest n (distinct: 10 for 2 targets); "
                     "built by descriptives.crowding\n")
            w = csv.DictWriter(fh, fieldnames=["model", "setting", "background"])
            w.writeheader()
            w.writerows(rows)
        written.append(str(p))
    return {"out": written}


def dose_response(table_csv: Path, out_dir: Path) -> dict:
    """Appendix dose-response data under PLAIN: mean share of P over summaries at n = 1, 5 and 20 for each support
    type (20 means the highest n: DISTINCT 10 for targets without 20; n = 1 is shared by all support types).
    One file per summarizer (dose_<model>.csv), rows (support, n, share)."""
    with table_csv.open() as f:
        R = [r for r in csv.DictReader(f) if r["prompt"] == "PLAIN"]
    has20 = {r["target"] for r in R if r["collection"] == "distinct_n20"}
    codes = {"google/gemini-3.1-flash-lite": "gemini", "claude-haiku-5-5": "haiku", "llama3.1:8b": "llama",
             "qwen2.5:7b-instruct": "qwen"}
    written = []
    for m, code in codes.items():
        rows = []
        for sup, name in (("verbatim", "Exact copies"), ("paraphrase", "Paraphrased"), ("distinct", "Distinct")):
            picks = {1: lambda r: r["collection"] == "n1", 5: lambda r, s=sup: r["collection"] == f"{s}_n5"}
            picks[20] = (lambda r: r["collection"] == ("distinct_n20" if r["target"] in has20 else "distinct_n10")) \
                if sup == "distinct" else (lambda r, s=sup: r["collection"] == f"{s}_n20")
            for n, f in picks.items():
                rs = [r for r in R if r["model"] == m and f(r)]
                if rs:
                    rows.append({"support": name, "comments": n, "share": round(sum(float(r["share_p"]) for r in rs) / len(rs), 6)})
        p = out_dir / f"dose_{code}.csv"
        with p.open("w", newline="") as fh:
            fh.write(f"# Mean share of P over PLAIN summaries at n = 1, 5, 20 (distinct: 10 for 2 targets at 20), from "
                     f"{table_csv.name} (AI-made judge labels, claude-sonnet-5-5); built by descriptives.dose_response\n")
            w = csv.DictWriter(fh, fieldnames=["support", "comments", "share"])
            w.writeheader()
            w.writerows(rows)
        written.append(str(p))
    return {"out": written}
