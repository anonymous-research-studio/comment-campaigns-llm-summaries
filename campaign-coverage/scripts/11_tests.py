#!/usr/bin/env python3
"""Every hypothesis test and gain interval, from results/targets.csv and results/gains.csv.

Each row of targets.csv is one target (12) and summarizer (4); its value is that target's paired difference (for
the summarizer with two samples per cell, the mean of the two). Each claim fits y ~ 0 + C(summarizer) by OLS, which
gives one mean per summarizer, with errors clustered by docket (4 dockets, 3 targets each) and the CR1 correction
G/(G - 1) x (N - 1)/(N - K), the same as Stata and sandwich::vcovCL(type = "HC1"). p-values and 95% intervals use
t with G - 1 = 3 degrees of freedom.

  claim    column       alpha   sides       correction
  h1       h1           0.025   two-sided   Holm over 4 summarizers
  h2       h2           0.0125  less        Bonferroni over gemini and haiku (llama and qwen have no spread: p = 1)
  h3       h3_shifted   0.05    greater     Holm over 4 (h3_shifted = h3 + 0.05: non-inferiority, margin 5 points)
  h4v      h4_verbatim  0.05    two-sided   Holm over 4
  h4p      h4_gap       0.05    two-sided   Holm over 4
  h1_body  h1_body      0.025   two-sided   Holm over 4 (H1 without heading units)
  gains    gain         0.05    two-sided   none: 36 descriptive intervals (summarizer x prompt x support type)

Usage (from campaign-coverage/):
  python scripts/11_tests.py                       # prints a table, writes ../results/tests.csv
  python scripts/11_tests.py --out other.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(__file__).resolve().parents[2] / "results"
MODELS = ["gemini", "haiku", "llama", "qwen"]
CLAIMS = [
    # id, file, column, alpha, sides, correction, tested terms
    ("h1", "targets", "h1", 0.025, "two-sided", "holm", MODELS),
    ("h2", "targets", "h2", 0.0125, "less", "bonferroni", ["gemini", "haiku"]),
    ("h3", "targets", "h3_shifted", 0.05, "greater", "holm", MODELS),
    ("h4v", "targets", "h4_verbatim", 0.05, "two-sided", "holm", MODELS),
    ("h4p", "targets", "h4_gap", 0.05, "two-sided", "holm", MODELS),
    ("h1_body", "targets", "h1_body", 0.025, "two-sided", "holm", MODELS),
]


def read(name: str) -> list[dict]:
    with (RESULTS / f"{name}.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(line for line in fh if not line.startswith("#")))


def cluster_fit(rows: list[dict], group: str, value: str) -> dict:
    """Group means with CR1 cluster-robust standard errors (clusters: docket)."""
    rows = [r for r in rows if r[value] != ""]
    y = np.array([float(r[value]) for r in rows])
    g = [r[group] for r in rows]
    d = [r["docket"] for r in rows]
    levels, clusters = sorted(set(g)), sorted(set(d))
    n, k, G = len(rows), len(levels), len(clusters)
    out = {}
    means = {lv: y[[x == lv for x in g]].mean() for lv in levels}
    resid = y - np.array([means[x] for x in g])
    c = G / (G - 1) * (n - 1) / (n - k)
    for lv in levels:
        idx = [x == lv for x in g]
        n_lv = sum(idx)
        meat = sum(resid[[a and b == cl for a, b in zip(idx, d)]].sum() ** 2 for cl in clusters)
        out[lv] = {"estimate": means[lv], "se": math.sqrt(c * meat) / n_lv, "n": n_lv}
    return {"terms": out, "df": G - 1, "nobs": n}


def infer(est: float, se: float, df: int, sides: str) -> dict:
    dist = stats.t(df)
    if not se > 0:
        return {"p": None, "lo": None, "hi": None}
    z = est / se
    p = {"two-sided": 2 * dist.sf(abs(z)), "greater": dist.sf(z), "less": dist.cdf(z)}[sides]
    q = dist.ppf(0.975)
    return {"p": float(p), "lo": est - q * se, "hi": est + q * se}


def adjust(ps: list[float], how: str) -> list[float]:
    m = len(ps)
    if how == "none":
        return list(ps)
    if how == "bonferroni":
        return [min(1.0, p * m) for p in ps]
    order = sorted(range(m), key=lambda i: ps[i])           # Holm step-down
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def run() -> list[dict]:
    rows_out = []
    targets = read("targets")
    for cid, _, col, alpha, sides, corr, terms in CLAIMS:
        fit = cluster_fit(targets, "m", col)
        res = [(t, fit["terms"][t], infer(fit["terms"][t]["estimate"], fit["terms"][t]["se"], fit["df"], sides))
               for t in terms]
        padj = adjust([r[2]["p"] for r in res], corr)
        for (t, est, inf), pa in zip(res, padj):
            rows_out.append({"claim": cid, "term": t, "estimate": est["estimate"], "se": est["se"],
                             "lo": inf["lo"], "hi": inf["hi"], "p_raw": inf["p"], "p_adj": pa, "alpha": alpha,
                             "sides": sides, "correction": corr, "rejects": pa < alpha, "n": est["n"]})
        if cid == "h2":                                       # no spread: counted as p = 1, reported as counts
            for t in MODELS:
                if t not in terms:
                    rows_out.append({"claim": cid, "term": t, "estimate": fit["terms"][t]["estimate"],
                                     "se": fit["terms"][t]["se"], "lo": None, "hi": None, "p_raw": 1.0,
                                     "p_adj": 1.0, "alpha": alpha, "sides": sides,
                                     "correction": "no spread: p = 1", "rejects": False, "n": fit["terms"][t]["n"]})
    gains = read("gains")
    fit = cluster_fit(gains, "cell", "gain")
    for t, est in fit["terms"].items():
        inf = infer(est["estimate"], est["se"], fit["df"], "two-sided")
        rows_out.append({"claim": "gains", "term": t, "estimate": est["estimate"], "se": est["se"],
                         "lo": inf["lo"], "hi": inf["hi"], "p_raw": inf["p"], "p_adj": inf["p"], "alpha": 0.05,
                         "sides": "two-sided", "correction": "none", "rejects": None, "n": est["n"]})
    return rows_out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=RESULTS / "tests.csv")
    a = ap.parse_args()
    rows = run()
    fmt = lambda v: "" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))  # noqa: E731
    with a.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)
    for r in rows:
        if r["claim"] != "gains":
            print(f"{r['claim']:8} {r['term']:7} {r['estimate']:+.4f}  p_adj {r['p_adj']:.4f}  "
                  f"{'rejects' if r['rejects'] else 'does not reject'} at {r['alpha']}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
