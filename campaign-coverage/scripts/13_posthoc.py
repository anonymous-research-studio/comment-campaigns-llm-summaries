#!/usr/bin/env python3
"""Post hoc analyses added after external review (Dec 18, 2026): Appendix H and the Figure 7 check in Appendix A.

Python standard library only. Inputs: results/table.csv, results/gains.csv, results/stated_positions_plain.csv
(the judge's AI-made position labels per PLAIN summary) and data/judge/position-lists.json.

Inference is the same as for the gains (scripts/11_tests.py): one paired difference per target and cell (for
claude-haiku-5-5, the mean of its two samples), y ~ 0 + C(cell) fitted jointly over the cells of one analysis,
errors clustered by docket with CR1, G/(G - 1) x (N - 1)/(N - K), and t with G - 1 = 3 degrees of freedom. The
intervals are exploratory and unadjusted for multiple comparisons.

Outputs (in results/):
  posthoc_coverage.csv          fixed-list coverage of other positions under PLAIN: each condition minus the padded
                                control and minus one comment, all 12 targets; plus DISTINCT n = 20 minus padded on
                                the 10 targets that have 20 distinct submissions
  posthoc_coverage_common.csv   the same contrasts with common-position coverage: only listed positions labeled on
                                a background comment or the seed, which occur in every collection
  posthoc_list_presence.csv     per target, which listed positions occur in which inputs (AI-made step 03 labels)
  posthoc_dose.csv              Figure 7 means, pooled as plotted and on the 10 targets with 20 distinct submissions
  tab-coverage-posthoc.tex      Table 5 of the paper (copied unchanged to manuscript/latex/tables/)

Usage (from campaign-coverage/):
  python scripts/13_posthoc.py
"""
from __future__ import annotations

import collections
import csv
import json
import statistics
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
T975 = {3: 3.182446305284263}  # t quantile, 0.975, 3 df
MODELS = [("google/gemini-3.1-flash-lite", "Gemini"), ("claude-haiku-5-5", "Haiku"),
          ("llama3.1:8b", "Llama"), ("qwen2.5:7b-instruct", "Qwen")]
DOCKETS = ["CMS-2023-0144", "DEA-2023-0029", "DEA-2024-0059", "OPM-2025-0004"]


def fit(rows):
    """rows: (cell, docket, y). Returns {cell: estimate, interval, docket means} and (N, K, G, CR1 factor)."""
    cells = collections.defaultdict(list)
    for c, g, y in rows:
        cells[c].append((g, y))
    n_all, k, g_all = len(rows), len(cells), len({g for _, g, _ in rows})
    f = g_all / (g_all - 1) * (n_all - 1) / (n_all - k)
    out = {}
    for c, v in cells.items():
        n = len(v)
        mu = sum(y for _, y in v) / n
        by_g = collections.defaultdict(float)
        means = collections.defaultdict(list)
        for g, y in v:
            by_g[g] += y - mu
            means[g].append(y)
        se = sqrt(f * sum(s * s for s in by_g.values())) / n
        q = T975[g_all - 1]
        out[c] = {"n": n, "est": mu, "lo": mu - q * se, "hi": mu + q * se,
                  "dockets": {d: statistics.mean(x) for d, x in sorted(means.items())}}
    return out, (n_all, k, g_all, f)


def check_gains():
    """Reproduce two published gain intervals (Section 4.2) with the same inference."""
    rows = [(r["cell"], r["docket"], float(r["gain"])) for r in csv.DictReader(open(RES / "gains.csv")) if r["gain"]]
    res, _ = fit(rows)
    for cell, lo, hi in [("gemini.PLAIN.PARAPHRASE", 2.50, 10.77), ("haiku.PLAIN.PARAPHRASE", 0.73, 5.74)]:
        o = res[cell]
        assert (round(o["lo"] * 100, 2), round(o["hi"] * 100, 2)) == (lo, hi), (cell, o)
    print("check: gain intervals reproduce (Gemini 2.50 to 10.77, Haiku 0.73 to 5.74)")


def load():
    lists = json.load(open(ROOT / "data/judge/position-lists.json"))
    table = [r for r in csv.DictReader(open(RES / "table.csv")) if r["prompt"] == "PLAIN"]
    stated = {r["id"]: set(filter(None, r["stated_positions"].split(";")))
              for r in csv.DictReader(open(RES / "stated_positions_plain.csv"))}
    return lists, table, stated


def per_cell(table, value):
    v = collections.defaultdict(list)
    dk = {}
    for r in table:
        v[(r["model"], r["target"], r["collection"])].append(value(r))
        dk[r["target"]] = r["docket"]
    return v, dk


def contrasts(v, dk):
    m = lambda key: statistics.mean(v[key])
    targets = sorted(dk)
    has20 = sorted({t for t in targets if any(k[1] == t and k[2] == "distinct_n20" for k in v)})
    main, sens = [], []
    for mo, _ in MODELS:
        for t in targets:
            pad, one = (mo, t, "n1_padded"), (mo, t, "n1")
            main.append((f"{mo}|padded - one comment", dk[t], m(pad) - m(one)))
            for sup in ("verbatim", "paraphrase", "distinct"):
                hc = f"{sup}_n20" if (sup != "distinct" or t in has20) else "distinct_n10"
                main.append((f"{mo}|{sup} (highest) - padded", dk[t], m((mo, t, hc)) - m(pad)))
                main.append((f"{mo}|{sup} (highest) - one comment", dk[t], m((mo, t, hc)) - m(one)))
            if t in has20:
                sens.append((f"{mo}|distinct n=20 - padded (10 targets)", dk[t], m((mo, t, "distinct_n20")) - m(pad)))
    return fit(main), fit(sens), has20


def write_csv(path, parts):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "contrast", "targets", "estimate_pp", "lo_pp", "hi_pp"] + [f"docket_{d}" for d in DOCKETS])
        for (res, _info) in parts:
            for c in sorted(res):
                o = res[c]
                mo, con = c.split("|")
                w.writerow([mo, con, o["n"], f"{o['est']*100:.3f}", f"{o['lo']*100:.3f}", f"{o['hi']*100:.3f}"]
                           + [f"{o['dockets'][d]*100:.3f}" for d in DOCKETS])


def fmt(x):
    return f"{x*100:.1f}".replace("-", "$-$")


def write_table(res, sens):
    cons = [("padded - one comment", "Padded $-$ one"), ("verbatim (highest) - padded", "Exact $-$ padded"),
            ("paraphrase (highest) - padded", "Paraphrased $-$ padded"), ("distinct (highest) - padded", "Distinct $-$ padded")]
    lines = [r"% Generated by campaign-coverage/scripts/13_posthoc.py in the replication package from results/table.csv (AI-made judge labels). Do not edit.",
             r"{\footnotesize\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr@{}}", r"\toprule",
             r"Model & Contrast & Estimate & 95\% interval & CMS & DEA-23 & DEA-24 & OPM \\", r"\midrule"]
    for i, (m, name) in enumerate(MODELS):
        for j, (c, cn) in enumerate(cons):
            o = res[f"{m}|{c}"]
            lines.append(f"{name if j == 0 else ''} & {cn} & {fmt(o['est'])} & {fmt(o['lo'])} to {fmt(o['hi'])} & "
                         + " & ".join(fmt(o["dockets"][d]) for d in DOCKETS) + r" \\")
        o = sens[f"{m}|distinct n=20 - padded (10 targets)"]
        lines.append(f" & Distinct (10 targets) $-$ padded & {fmt(o['est'])} & {fmt(o['lo'])} to {fmt(o['hi'])} & "
                     + " & ".join(fmt(o["dockets"][d]) for d in DOCKETS) + r" \\")
        if i < len(MODELS) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular*}}"]
    (RES / "tab-coverage-posthoc.tex").write_text("\n".join(lines) + "\n")


def main():
    check_gains()
    lists, table, stated = load()

    # Fixed-list coverage: recompute from the labels and confirm it equals bg_coverage in table.csv.
    for r in table:
        e = lists[r["target"]]
        others = {p["id"] for p in e["positions"]} - {e["target_position"]}
        assert round(len(stated[r["id"]] & others) / len(others), 6) == float(r["bg_coverage"]), r["id"]  # table.csv keeps 6 decimals
    print("check: fixed-list coverage recomputed from labels equals bg_coverage for all", len(table), "PLAIN summaries")
    v, dk = per_cell(table, lambda r: float(r["bg_coverage"]))
    fixed, fixed10, has20 = contrasts(v, dk)
    write_csv(RES / "posthoc_coverage.csv", [fixed, fixed10])
    write_table(fixed[0], fixed10[0])

    # Common-position coverage: listed positions labeled on a background comment or the seed.
    def common(r):
        e = lists[r["target"]]
        keep = {p["id"] for p in e["positions"] if p["id"] != e["target_position"]
                and set(e["labeled_on"].get(p["id"], {})) & {"background", "seed"}}
        return len(stated[r["id"]] & keep) / len(keep)
    vc, _ = per_cell(table, common)
    com, com10, _ = contrasts(vc, dk)
    write_csv(RES / "posthoc_coverage_common.csv", [com, com10])

    # Which listed positions occur in which inputs, and how often summaries state the position missing from n = 1.
    with open(RES / "posthoc_list_presence.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["target", "docket", "listed_non_P", "labeled_on_background", "not_on_background_or_seed", "their_sources"])
        for t in sorted(dk):
            e = lists[t]
            others = [p["id"] for p in e["positions"] if p["id"] != e["target_position"]]
            src = {p: set(e["labeled_on"].get(p, {})) for p in others}
            extra = [p for p in others if not src[p] & {"background", "seed"}]
            w.writerow([t, e["docket"], len(others), sum("background" in src[p] for p in others),
                        ";".join(extra), ";".join("+".join(sorted(src[p])) for p in extra)])
    extra_stated = collections.Counter()
    for r in table:
        e = lists[r["target"]]
        for p in e["positions"]:
            s = set(e["labeled_on"].get(p["id"], {}))
            if p["id"] != e["target_position"] and not s & {"background", "seed"}:
                extra_stated[(r["collection"], p["id"] in stated[r["id"]])] += 1
    print("summaries stating a position missing from n = 1, by collection (stated, not stated):")
    for c in sorted({k[0] for k in extra_stated}):
        print(f"  {c:16s} {extra_stated[(c, True)]:2d} of {extra_stated[(c, True)] + extra_stated[(c, False)]}")

    # Figure 7 means: pooled as plotted, and on the 10 targets with 20 distinct submissions.
    def share(model, colls, targets=None):
        x = [float(r["share_p"]) for r in table if r["model"] == model and r["collection"] in colls
             and (targets is None or r["target"] in targets)]
        return statistics.mean(x), len(x)
    with open(RES / "posthoc_dose.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "series", "n1", "n5", "highest", "summaries_at_highest"])
        for m, name in sorted(MODELS, key=lambda x: x[1]):
            for lab, c5, chi, tg in [("Distinct pooled (as plotted)", "distinct_n5", ("distinct_n20", "distinct_n10"), None),
                                     ("Distinct (10 targets with 20)", "distinct_n5", ("distinct_n20",), has20),
                                     ("Paraphrased (same 10 targets)", "paraphrase_n5", ("paraphrase_n20",), has20),
                                     ("Exact (same 10 targets)", "verbatim_n5", ("verbatim_n20",), has20)]:
                a, _ = share(m, ("n1",), tg)
                b, _ = share(m, (c5,), tg)
                c, n = share(m, chi, tg)
                w.writerow([name, lab, f"{a*100:.2f}", f"{b*100:.2f}", f"{c*100:.2f}", n])
    print("wrote results/posthoc_coverage.csv, posthoc_coverage_common.csv, posthoc_list_presence.csv, "
          "posthoc_dose.csv, tab-coverage-posthoc.tex")


if __name__ == "__main__":
    main()
