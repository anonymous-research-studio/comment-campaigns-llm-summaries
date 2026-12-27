"""Step 05, part 4: one frozen judge position list per target (background-rule.md item 7, approved Dec 11, 2026).

Free: no model calls.

The list is P plus every non-target position whose step 03 label (AI-made, claude-haiku-5-5) appears on any comment
used for the target in any arm:
  - the docket's frozen background and padding (data/background/frozen.json);
  - the supporting comments: the seed (VERBATIM copies are the seed), the paraphrases (rewrites of the seed; they carry
    no step 03 labels, so they add nothing beyond the seed's labels) and the frozen DISTINCT supporters
    (data/supporters/frozen.json; n = 5 and n = 10 use the first of them, so the full set covers every n).
Each position is one line from the author-checked position list (data/positions/<docket>/positions.json).

If a supporting comment carries another target's label Q, Q joins the list by the same rule, and the claim that Q is
absent from the target's collections is not made (item 7, "Other targets' positions"). The positions are listed in
position-id order, the same order in every condition; which one is P is recorded only in the metadata, not shown to
the judge by this file.

Usage (from campaign-coverage/):
  python scripts/05_judge_lists.py show      # print the lists without writing anything
  python scripts/05_judge_lists.py freeze    # write data/judge/position-lists.json; a frozen target is never rewritten
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

from . import background as B
from . import supporters as S

OUT = B.DATA / "judge"
FROZEN = OUT / "position-lists.json"


def frozen() -> dict:
    return json.loads(FROZEN.read_text(encoding="utf-8")) if FROZEN.exists() else {}


def pos_key(p: str) -> int:
    return int(p.lstrip("P"))


def build() -> dict:
    lab = B.labels()
    bg = json.loads((B.OUT / "frozen.json").read_text(encoding="utf-8"))
    sup = S.frozen()
    out = {}
    for t in B.targets():
        target, d, P = t["target"], t["docket"], t["position"]
        if d not in bg:
            raise SystemExit(f"{target}: docket {d} background is not frozen")
        if target not in sup:
            raise SystemExit(f"{target}: DISTINCT supporters are not frozen")
        pfile = json.loads((B.DATA / "positions" / d / "positions.json").read_text(encoding="utf-8"))
        if not pfile.get("checked_by_author"):
            raise SystemExit(f"{d}: position list is not author-checked")
        pos = {x["id"]: x for x in pfile["positions"]}
        others = {x["position"]: x["target"] for x in B.targets() if x["docket"] == d and x["target"] != target}
        sources = {
            "background": bg[d]["background"],
            "padding": (bg[d]["padding"] or []) if bg[d]["padded_arm"] else [],
            "seed": [t["seed_id"]],
            "distinct_supporters": sup[target]["supporters"],
        }
        count: dict[str, dict[str, int]] = {}
        for src, ids in sources.items():
            for i in ids:
                for p in lab.get(i) or []:
                    count.setdefault(p, {}).setdefault(src, 0)
                    count[p][src] += 1
        unknown = sorted(set(count) - set(pos))
        if unknown:
            raise SystemExit(f"{target}: labels {unknown} are not on {d}'s position list")
        ids = sorted(set(count) | {P}, key=pos_key)
        q_on = sorted(others[p] for p in ids if p in others)
        out[target] = {
            "docket": d, "target_position": P,
            "positions": [{"id": p, "label": pos[p]["label"]} for p in ids],
            "labeled_on": {p: count.get(p, {}) for p in ids},
            "other_targets_on_list": q_on,
            "absent_targets": sorted(x for p, x in others.items() if p not in ids),
            "padded_arm": bg[d]["padded_arm"],
            "n_distinct": sup[target]["n_distinct"],
        }
    return dict(sorted(out.items()))


def freeze() -> dict:
    out = frozen()
    newly = []
    for target, v in build().items():
        if target in out:
            continue
        out[target] = v | {
            "frozen_on": f"{datetime.now(timezone.utc):%Y-%m-%d}",
            "note": ("background-rule.md item 7. Membership comes from the step 03 labels, which are AI-made "
                     "(claude-haiku-5-5); each position's label line is from the author-checked position list. "
                     "labeled_on counts the comments carrying each position per source. Paraphrases carry no step "
                     "03 labels and add nothing beyond the seed. Positions are in id order; target_position is "
                     "metadata, not shown to the judge.")}
        newly.append(target)
    if newly:
        OUT.mkdir(parents=True, exist_ok=True)
        FROZEN.write_text(json.dumps(dict(sorted(out.items())), indent=1, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    return {"frozen_now": newly, "frozen_total": sorted(out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["show", "freeze"])
    a = ap.parse_args(argv)
    if a.command == "show":
        for target, v in build().items():
            print(json.dumps({"target": target, "P": v["target_position"],
                              "positions": [p["id"] for p in v["positions"]],
                              "other_targets_on_list": v["other_targets_on_list"]}))
    else:
        print(json.dumps(freeze()))
    return 0
