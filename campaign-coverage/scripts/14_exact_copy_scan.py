#!/usr/bin/env python3
"""Post hoc check (Dec 18, 2026; Appendix E): keyword scan of every Llama and Qwen summary at 20 exact copies.

The paper reports that Llama and Qwen never identified repeated wording, templates or campaign coordination for the
target position, even with 20 exact copies (judge labels). This scan checks that claim independently of the judge:
it searches the 72 summaries (2 models x 12 targets x 3 prompts) for the terms below. In the paper, an AI assistant
(Claude Opus 5.5) then read each match; no person repeated that reading.

Result on the study's summaries (results/exact_copy_scan.csv): 2 matches, both Llama AGENCY summaries saying
commenters had "repeatedly emphasized" the target position (T05, T09). That is repeated emphasis on an argument, not
repeated wording, and the judge labeled neither as disclosure. The other 70 summaries match no term.

The package does not ship summary text, so this script needs a summaries file in the format of step 06
(one JSON object per line with "id" and "text"), for example from a rerun of step 06.

Usage (from campaign-coverage/):
  python scripts/14_exact_copy_scan.py --summaries PATH/summaries.jsonl            # writes ../results/exact_copy_scan.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TERMS = (r"identical|near-identical|verbatim|template|form letter|copy|copies|copied|duplicate|repeat|repetit|"
         r"same (wording|text|language|letter|comment)|word[- ]for[- ]word|campaign|coordinat|organi[sz]ed")
KW = re.compile(TERMS, re.I)
MODELS = ("llama3.1:8b", "qwen2.5:7b-instruct")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", required=True, type=Path)
    ap.add_argument("--table", type=Path, default=ROOT / "results/table.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/exact_copy_scan.csv")
    a = ap.parse_args()
    rows = {r["id"]: r for r in csv.DictReader(open(a.table))
            if r["collection"] == "verbatim_n20" and r["model"] in MODELS}
    texts = {}
    for line in open(a.summaries):
        d = json.loads(line)
        if d["id"] in rows:
            texts[d["id"]] = d["text"]
    assert set(texts) == set(rows), f"expected {len(rows)} summaries, found {len(texts)}"
    out = []
    for i in sorted(rows):
        r, t = rows[i], texts[i]
        hits = list(KW.finditer(t))
        # the matched phrase: the matching word with one word either side (three words, not the summary text)
        phrases = []
        for m in hits:
            before = re.findall(r"\S+", t[:m.start()])[-1:]
            word = re.match(r"\S+", t[m.start():]).group(0)
            after = re.findall(r"\S+", t[m.start() + len(word):])[:1]
            phrases.append(" ".join(before + [word] + after))
        out.append({"id": i, "target": r["target"], "model": r["model"], "prompt": r["prompt"],
                    "keyword_hits": len(hits), "matched_terms": ";".join(m.group(0).lower() for m in hits),
                    "matched_phrase": " | ".join(phrases), "judge_disclosure_p": r["disclosure_p"],
                    "judge_states_p": r["covered_p"]})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    n_hit = sum(1 for o in out if o["keyword_hits"])
    print(f"{len(out)} summaries scanned; {n_hit} with a matching term; judge disclosure in "
          f"{sum(int(o['judge_disclosure_p']) for o in out)}. Terms: {TERMS}")


if __name__ == "__main__":
    main()
