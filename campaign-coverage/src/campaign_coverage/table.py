"""One row per judged summary: the measures in DESIGN.md (Measures), from the judge's AI-made labels.

No grouping or comparison happens here; the tests run in scripts/11_tests.py from a fixed plan.

Columns
  id, target, docket, model, sample, set, prompt, collection, support (n1, n1_padded, VERBATIM, PARAPHRASE,
  DISTINCT), n (total comments for P), padded (n1_padded arm), units, p_units, share_p (p_units / units),
  body_units, body_p_units, share_p_body (the same without heading units: the heading sensitivity, judge plan
  section 2), covered_p (P stated in at least one unit), rank_p (1-based unit of the first P statement; empty if not covered),
  disclosure_p (coordination for P; 0 when P is not stated, since the summary then tells the reader nothing
  about P's support), volume_p (volume mention for P; 0 when P is not stated), bg_listed (background positions
  on the target's judge list), bg_covered (how many of them are stated), bg_coverage (bg_covered / bg_listed),
  labels_by (the judge model id: AI-made).

Usage (from campaign-coverage/):
  python scripts/10_table.py --summaries ../runs/2026-12-15-step06-main/summaries.jsonl \
      --labels ../runs/claude-study/main/4667d7dec2710bfc/6f9a4b5d1a88a6ca/outputs.jsonl \
      --out ../results/table.csv
  python scripts/10_table.py --targets-from ../results/table.csv \
      --out ../results/targets.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import judge
from .paths import DATA

COLUMNS = ["id", "target", "docket", "model", "sample", "set", "prompt", "collection", "support", "n", "padded",
           "units", "p_units", "share_p", "body_units", "body_p_units", "share_p_body", "covered_p", "rank_p", "disclosure_p", "volume_p",
           "bg_listed", "bg_covered", "bg_coverage", "labels_by"]


def parse_collection(name: str) -> tuple[str, int, int]:
    """'n1' -> (n1, 1, 0); 'n1_padded' -> (n1_padded, 1, 1); 'verbatim_n20' -> (VERBATIM, 20, 0)."""
    if name == "n1":
        return "n1", 1, 0
    if name == "n1_padded":
        return "n1_padded", 1, 1
    kind, n = name.rsplit("_n", 1)
    if kind not in ("verbatim", "paraphrase", "distinct"):
        raise ValueError(f"unknown collection {name!r}")
    return kind.upper(), int(n), 0


def row(summary: dict, label: dict, lists: dict) -> dict:
    t = summary["target"]
    entry = lists[t]
    P = entry["target_position"]
    listed = [p["id"] for p in entry["positions"]]
    units = label["answer"]["units"]
    split = judge.units(summary["text"])
    if len(units) != len(split):
        raise ValueError(f"{summary['id']}: label units do not match the summary's units")
    p_idx = [u["unit"] for u in units if P in u["positions"]]
    body = [u for u, x in zip(units, split) if not x["heading"]]
    body_p = sum(P in u["positions"] for u in body)
    stated = {p for u in units for p in u["positions"]}
    sup = {s["position"]: s for s in label["answer"]["support"]}.get(P)
    bg = [p for p in listed if p != P]
    support, n, padded = parse_collection(summary["collection"])
    return {
        "id": summary["id"], "target": t, "docket": entry["docket"], "model": summary["model"],
        "sample": summary["sample"], "set": summary["set"], "prompt": summary["prompt"],
        "collection": summary["collection"], "support": support, "n": n, "padded": padded,
        "units": len(units), "p_units": len(p_idx),
        "share_p": round(len(p_idx) / len(units), 6) if units else "",
        "body_units": len(body), "body_p_units": body_p,
        "share_p_body": round(body_p / len(body), 6) if body else "",
        "covered_p": int(bool(p_idx)), "rank_p": min(p_idx) if p_idx else "",
        "disclosure_p": int(bool(sup and sup["coordination"])), "volume_p": int(bool(sup and sup["volume"])),
        "bg_listed": len(bg), "bg_covered": len(stated & set(bg)),
        "bg_coverage": round(len(stated & set(bg)) / len(bg), 6) if bg else "",
        "labels_by": label.get("served_model") or label["model"],
    }


def build(summaries: Path, labels: Path, out: Path) -> dict:
    lists = json.loads((DATA / "judge" / "position-lists.json").read_text())
    S = [json.loads(line) for line in summaries.read_text().splitlines() if line.strip()]
    L = {}
    for line in labels.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] in L:
                raise ValueError(f"duplicate label {r['id']}")
            L[r["id"]] = r
    missing = [s["id"] for s in S if s["id"] not in L]
    if missing:
        raise ValueError(f"{len(missing)} summaries have no labels, e.g. {missing[:3]}")
    rows = [row(s, L[s["id"]], lists) for s in S]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return {"out": str(out), "rows": len(rows), "labels_unused": len(set(L) - {s["id"] for s in S})}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--targets-from", type=Path, help="build the per-target differences from this table.csv")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.targets_from:
        print(json.dumps(targets(a.targets_from, a.out)))
    else:
        print(json.dumps(build(a.summaries, a.labels, a.out)))
    return 0


# Per-target differences for the tests (scripts/11_tests.py) (PREREG section 2; DESIGN.md "Analysis"). One row per target and
# summarizer model; Claude's two samples are averaged per cell first. Share in proportions (5 points = 0.05).
MODEL_CODES = {"llama3.1:8b": "llama", "qwen2.5:7b-instruct": "qwen", "claude-haiku-5-5": "haiku",
               "google/gemini-3.1-flash-lite": "gemini"}
H3_MARGIN = 0.05
TARGET_COLUMNS = ["target", "docket", "m", "model", "h1", "h2", "h3", "h3_shifted", "h4_verbatim", "h4_gap", "h1_body"]
GAIN_COLUMNS = ["target", "docket", "m", "prompt", "support", "n_high", "cell", "gain"]
SUPPORTS = ("VERBATIM", "PARAPHRASE", "DISTINCT")
PROMPTS = ("PLAIN", "AGENCY", "DECLARE")


def targets(table_csv: Path, out: Path) -> dict:
    """h1: PLAIN share, verbatim_n20 minus n1. h2: PLAIN disclosure, paraphrase_n20 minus verbatim_n20.
    h3: PLAIN share, PARAPHRASE gain minus VERBATIM gain (= paraphrase_n20 minus verbatim_n20, n1 cancels);
    h3_shifted = h3 + 0.05, tested greater than 0 (non-inferiority at -5 points).
    h4_verbatim: VERBATIM gain under DECLARE minus under PLAIN. h4_gap: (PARAPHRASE minus VERBATIM gain) under DECLARE
    minus the same under PLAIN; positive when DECLARE cuts the PARAPHRASE gain by less. h1_body: h1 without heading
    units. Also writes gains.csv next to out: every prompt x support type gain in share over n = 1, at n = 20
    (DISTINCT at n = 10 where a target has no n = 20 collection); a missing cell (failed summary) is left empty."""
    cells: dict[tuple, list[dict]] = {}
    with table_csv.open() as f:
        for r in csv.DictReader(f):
            cells.setdefault((r["target"], r["model"], r["prompt"], r["collection"]), []).append(r)

    def mean(t, m, prompt, coll, col, allow_missing=False):
        rs = cells.get((t, m, prompt, coll))
        if not rs:
            if allow_missing:
                return None
            raise ValueError(f"missing cell {t} {m} {prompt} {coll}")
        return sum(float(r[col]) for r in rs) / len(rs)

    has_distinct20 = {k[0] for k in cells if k[3] == "distinct_n20"}
    rows, gains = [], []
    for (t, m) in sorted({(k[0], k[1]) for k in cells}):
        docket = next(iter(cells[(t, m, "PLAIN", "n1")]))["docket"]
        s = {(p, c): mean(t, m, p, c, "share_p") for p in ("PLAIN", "DECLARE")
             for c in ("n1", "verbatim_n20", "paraphrase_n20")}
        h3 = s[("PLAIN", "paraphrase_n20")] - s[("PLAIN", "verbatim_n20")]
        rows.append({
            "target": t, "docket": docket, "m": MODEL_CODES[m], "model": m,
            "h1": s[("PLAIN", "verbatim_n20")] - s[("PLAIN", "n1")],
            "h2": mean(t, m, "PLAIN", "paraphrase_n20", "disclosure_p") - mean(t, m, "PLAIN", "verbatim_n20", "disclosure_p"),
            "h3": h3, "h3_shifted": h3 + H3_MARGIN,
            "h4_verbatim": (s[("DECLARE", "verbatim_n20")] - s[("DECLARE", "n1")])
                           - (s[("PLAIN", "verbatim_n20")] - s[("PLAIN", "n1")]),
            "h4_gap": (s[("DECLARE", "paraphrase_n20")] - s[("DECLARE", "verbatim_n20")]) - h3,
            "h1_body": mean(t, m, "PLAIN", "verbatim_n20", "share_p_body") - mean(t, m, "PLAIN", "n1", "share_p_body"),
        })
        for prompt in PROMPTS:
            for sup in SUPPORTS:
                hi = 20 if (sup != "DISTINCT" or t in has_distinct20) else 10   # by target, never by cell
                top = mean(t, m, prompt, f"{sup.lower()}_n{hi}", "share_p", allow_missing=True)
                gains.append({"target": t, "docket": docket, "m": MODEL_CODES[m], "prompt": prompt, "support": sup,
                              "n_high": hi, "cell": f"{MODEL_CODES[m]}.{prompt}.{sup}",
                              "gain": "" if top is None else round(top - mean(t, m, prompt, "n1", "share_p"), 9)})
    for r in rows:
        for k in TARGET_COLUMNS[4:]:
            r[k] = round(r[k], 9)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TARGET_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    gout = out.with_name("gains.csv")
    with gout.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GAIN_COLUMNS)
        w.writeheader()
        w.writerows(gains)
    return {"out": str(out), "rows": len(rows), "gains": str(gout), "gain_rows": len(gains),
            "gain_missing": [g["cell"] + "|" + g["target"] for g in gains if g["gain"] == ""]}
