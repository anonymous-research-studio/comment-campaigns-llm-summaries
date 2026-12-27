"""MinHash survival of the support for P (DESIGN.md "Free side analysis"; PREREG section 2, descriptive). No model calls.

For each target and each support type at its highest n (VERBATIM and PARAPHRASE at 20; DISTINCT at 20, or 10 where
the target has no 20), the whole collection (background, seed and support) is clustered exactly as step 02 clusters
a docket: word 5-grams, 128 permutations, MinHash seed 1, LSH candidates checked against the threshold, connected
components (clean.shingles, clean.cluster, clean.settings). Deduplication keeps one comment per cluster.

DOCKET (arXiv:2611.17914) gives no numeric threshold (config.json "minhash" note), so every threshold in the
config's sensitivity list (0.5, 0.7, 0.9) is reported.

Columns (one row per target x support type x threshold)
  target, docket, set (main or pilot), support, n (seed plus copies), threshold, survivors (clusters among the
  seed and its copies: what remains of P's support after deduplication), merged_background (background comments that
  fall into a cluster with P's support), jaccard_mean, jaccard_max (exact word 5-gram Jaccard between the seed and
  each copy, without MinHash).

Usage (from campaign-coverage/):
  python scripts/10_minhash.py --out ../results/minhash.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import clean
from .paths import DATA

MAIN = ("T01", "T03", "T04", "T05", "T06", "T07", "T09", "T11", "T12", "T13", "T15", "T16")
COLUMNS = ["target", "docket", "set", "support", "n", "threshold", "survivors", "merged_background",
           "jaccard_mean", "jaccard_max"]


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def survival(items: list[dict], s: dict, thresholds: list[float]) -> list[dict]:
    from datasketch import MinHash
    sh = {f"{i}": clean.shingles(x["text"], s["shingle_words"]) for i, x in enumerate(items)}
    sigs = {}
    for k, v in sh.items():
        m = MinHash(num_perm=s["num_perm"], seed=s["seed"])
        m.update_batch(list(v))
        sigs[k] = m
    support = [f"{i}" for i, x in enumerate(items) if x["source"] != "background"]
    seed = next(f"{i}" for i, x in enumerate(items) if x["source"] == "seed")
    background = [f"{i}" for i, x in enumerate(items) if x["source"] == "background"]
    js = [jaccard(sh[seed], sh[k]) for k in support if k != seed]
    out = []
    for t in thresholds:
        comp = clean.cluster(sigs, t, s["num_perm"])
        sup_clusters = {comp[k] for k in support}
        out.append({"threshold": t, "n": len(support), "survivors": len(sup_clusters),
                    "merged_background": sum(comp[k] in sup_clusters for k in background),
                    "jaccard_mean": round(sum(js) / len(js), 4) if js else "",
                    "jaccard_max": round(max(js), 4) if js else ""})
    return out


def run(out: Path) -> dict:
    s = clean.settings()
    thresholds = sorted(json.loads((clean.CONFIG).read_text())["design"]["minhash"]["sensitivity"])
    rows = []
    for f in sorted((DATA / "collections").glob("T*.json")):
        d = json.loads(f.read_text())
        t = d["target"]
        colls = d["collections"]
        for sup in ("verbatim", "paraphrase", "distinct"):
            name = f"{sup}_n20" if f"{sup}_n20" in colls else f"{sup}_n10"
            if name not in colls:
                continue
            for r in survival(colls[name]["items"], s, thresholds):
                rows.append({"target": t, "docket": d["docket"], "set": "main" if t in MAIN else "pilot",
                             "support": sup.upper(), **r})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return {"out": str(out), "rows": len(rows), "settings": {k: s[k] for k in ("shingle_words", "num_perm", "seed")},
            "thresholds": thresholds}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.out)))
    return 0
