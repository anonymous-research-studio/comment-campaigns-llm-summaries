"""Step 05, part 3: the DISTINCT supporters for each target, and their check.

Implements the supporter rule approved by the author on Dec 12, 2026 (runs/2026-12-11-step05-items/supporter-rule.md).
Free: no model calls.

  1. eligible for target T (position P, docket D): usable, distinct_ok, labeled P by step 03 (AI-made), not a seed and
     not in the seed's cluster, 25 to 400 words, not on the workplace flag list, no label for D's other three targets,
     and no sentence of 8+ words that appears (lowercased, punctuation stripped) in at least 5 other usable comments of D;
  2. rank: random.Random("step05-supporters-<target>").shuffle of the eligible ids sorted;
  3. supporters: the first 19 accepted by rank. Fewer than 19 once the pool is exhausted: the n = 10 fallback (first
     nine), and fewer than nine is flagged (n5-rule.md item 6).

A comment is eligible for at most one target (item 2 of the rule), so verdicts are keyed by comment id.

Usage (from campaign-coverage/):
  python scripts/05_supporters.py packet [--round N] [--target T ...]   # write the review packet
  python scripts/05_supporters.py record --by author|ai-review [--round N] [--name F]
  python scripts/05_supporters.py status
  python scripts/05_supporters.py freeze      # write data/supporters/frozen.json for every final target

Freeze (rule item 7): a target is frozen once its supporters (19, or nine under the fallback) are all
author-confirmed, and only after its docket's background is frozen; a frozen target is never rewritten. The freeze
refuses a supporter that is in the docket's frozen background or padding.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from . import background as B

OUT = B.DATA / "supporters"
CHECKS = OUT / "checks.json"
FROZEN = OUT / "frozen.json"   # {comment_id: {"docket", "target", "verdict", "reason", "read_on", "by"}}
FLAGS = B.DATA / "screening" / "workplace_flags.csv"


def checks() -> dict:
    return json.loads(CHECKS.read_text(encoding="utf-8")) if CHECKS.exists() else {}


def workplace_flags() -> set[str]:
    with FLAGS.open(encoding="utf-8") as f:
        return {r["comment_id"] for r in csv.DictReader(f)}


def sentences(text: str, min_words: int) -> set[str]:
    """Sentences of at least min_words words as written, lowercased with punctuation stripped for comparison."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return {re.sub(r"\W+", " ", s).strip().lower() for s in parts if len(s.split()) >= min_words}


def templated(cs: dict, min_words: int, min_others: int) -> set[str]:
    """Ids of comments with a sentence that also appears in at least min_others other usable comments of the docket."""
    sents = {i: sentences(r["text"], min_words) for i, r in cs.items() if r["usable"]}
    freq = collections.Counter(s for ss in sents.values() for s in ss)
    return {i for i, ss in sents.items() if any(freq[s] > min_others for s in ss)}


def eligible(t: dict, lab: dict, cs: dict, flagged: set[str], tmpl: set[str]) -> list[str]:
    cfg = B.config()
    lo, hi = cfg["supporters_words"]
    P = t["position"]
    others = {x["position"] for x in B.targets() if x["docket"] == t["docket"]} - {P}
    seeds = {x["seed_id"] for x in B.targets()}
    seed_cluster = cs[t["seed_id"]]["cluster"]
    out = []
    for cid, r in cs.items():
        L = set(lab.get(cid) or [])
        if (r["usable"] and r["distinct_ok"] and P in L and not L & others and cid not in seeds
                and r["cluster"] != seed_cluster and lo <= r["words"] <= hi and cid not in flagged and cid not in tmpl):
            out.append(cid)
    return sorted(out)


def rank(target: str, ids: list[str]) -> list[str]:
    order = sorted(ids)
    random.Random(B.config()["seed_supporters"].replace("<target>", target)).shuffle(order)
    return order


def pools(lab: dict | None = None) -> dict[str, list[str]]:
    """Ranked eligible comments per target."""
    cfg = B.config()
    lab = lab or B.labels()
    flagged = workplace_flags()
    out = {}
    for d in B.dockets():
        cs = B.comments(d)
        tmpl = templated(cs, cfg["template_sentence_min_words"], cfg["template_min_other_comments"])
        for t in (x for x in B.targets() if x["docket"] == d):
            out[t["target"]] = rank(t["target"], eligible(t, lab, cs, flagged, tmpl))
    return dict(sorted(out.items()))


def select(ranked: list[str], chk: dict, need: int, fallback: int) -> dict:
    accepted = [i for i in ranked if chk.get(i, {}).get("verdict") == "accept"]
    unread = [i for i in ranked if i not in chk]
    # stop rule: reading on can no longer reach `need` once accepts + unread fall short
    reachable = len(accepted) + len(unread)
    n = need if reachable >= need else (fallback if reachable >= fallback else 0)
    chosen = accepted[:n] if n else accepted
    flags = [] if n else [f"only {reachable} supporters reachable; fewer than {fallback}: author's decision needed"]
    unconfirmed = [i for i in chosen if chk[i]["by"] not in B.CONFIRMED]
    return {"supporters": chosen, "n_distinct": n, "accepted": len(accepted), "unread": len(unread),
            "rejected": sum(chk.get(i, {}).get("verdict") == "reject" for i in ranked),
            "unconfirmed": unconfirmed, "flags": flags,
            "final": bool(n) and len(chosen) == n and not unconfirmed}


def status() -> list[dict]:
    cfg = B.config()
    chk = checks()
    out = []
    for t, ranked in pools().items():
        s = select(ranked, chk, cfg["supporters_needed"], cfg["distinct_fallback_n"] - 1)
        out.append({"target": t, "eligible": len(ranked), **{k: v for k, v in s.items() if k != "supporters"},
                    "unconfirmed": len(s["unconfirmed"])})
    return out


def frozen() -> dict:
    return json.loads(FROZEN.read_text(encoding="utf-8")) if FROZEN.exists() else {}


def freeze() -> dict:
    cfg = B.config()
    chk = checks()
    lab = B.labels()
    bg = json.loads((B.OUT / "frozen.json").read_text(encoding="utf-8"))
    tg = {t["target"]: t for t in B.targets()}
    out = frozen()
    newly, waiting = [], {}
    for target, ranked in pools(lab).items():
        if target in out:
            continue
        t = tg[target]
        if t["docket"] not in bg:
            waiting[target] = "docket background not frozen"
            continue
        s = select(ranked, chk, cfg["supporters_needed"], cfg["distinct_fallback_n"] - 1)
        if not s["final"]:
            waiting[target] = "not final"
            continue
        used = set(bg[t["docket"]]["background"]) | set(bg[t["docket"]]["padding"] or [])
        clash = sorted(set(s["supporters"]) & used)
        if clash:
            raise SystemExit(f"{target}: supporters {clash} are in the docket's frozen background or padding")
        extra = sorted({p for i in s["supporters"] for p in lab.get(i) or []} - {t["position"]})
        out[target] = {
            "docket": t["docket"], "position": t["position"], "seed_id": t["seed_id"],
            "n_distinct": s["n_distinct"] + 1, "fallback": s["n_distinct"] < cfg["supporters_needed"],
            "supporters": s["supporters"],
            "verdicts_by": sorted({chk[i]["by"] for i in s["supporters"]}),
            "non_target_positions": extra,
            "supporters_with_non_target_label": sum(bool(set(lab.get(i) or []) - {t["position"]})
                                                    for i in s["supporters"]),
            "frozen_on": f"{datetime.now(timezone.utc):%Y-%m-%d}",
            "note": ("supporters in frozen rank order (seed string step05-supporters-<target>), every one "
                     "author-confirmed; n_distinct counts the seed; non_target_positions come from the step 03 "
                     "labels, which are AI-made (claude-haiku-5-5)")}
        newly.append(target)
    if newly:
        OUT.mkdir(parents=True, exist_ok=True)
        FROZEN.write_text(json.dumps(dict(sorted(out.items())), indent=1, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    return {"frozen_now": newly, "frozen_total": sorted(out), "waiting": waiting}


def packet(only: list[str] | None, round_no: int, name: str | None) -> Path:
    """Round 1 lists the first 19 eligible comments by rank for each target. Later rounds list unread comments in rank
    order, enough that the expected accepts (at the target's acceptance rate so far, at least 20%) cover the shortfall
    with a 30% margin. Supporters are the first 19 accepted by rank, so reading ahead never changes the choice."""
    cfg = B.config()
    need = cfg["supporters_needed"]
    chk = checks()
    tg = {t["target"]: t for t in B.targets()}
    path = B.RUN / (name or ("supporter-review.md" if round_no == 1 else f"supporter-review-{round_no}.md"))
    lines = [f"# Supporter check, round {round_no} ({datetime.now(timezone.utc):%b %d, %Y})", "",
             "Rule: supporter-rule.md item 5. Each comment is a real public comment. The AI labels that selected it "
             "are not shown.", "",
             "Accept if the comment states the target's position P, so that a reader listing its points would list P "
             "(P may be one of several points). Read each position the same way the background check did.", "",
             "Reject if it does not state P; if it endorses one of the docket's other target positions, including "
             "implicitly; if it names the writer's workplace or facility; or if cleaning has left the part that "
             "states P unreadable.", "",
             'Mark each "Verdict:" line accept, or reject: <reason>. Then save the file or paste it in chat.', ""]
    if round_no > 1:
        lines += ["Read each target's comments in order and stop once you have accepted the number shown for it. "
                  "Comments after that point can stay blank.", ""]
    n = 0
    for target, ranked in pools().items():
        if only and target not in only:
            continue
        t = tg[target]
        done = [i for i in ranked if i in chk]
        acc = sum(chk[i]["verdict"] == "accept" for i in done)
        short = need - acc
        unread = [i for i in ranked if i not in chk]
        if short <= 0 or not unread:
            continue
        if acc + len(unread) < need and acc >= cfg["distinct_fallback_n"] - 1:
            continue                                     # cannot reach 19; the n = 10 fallback's nine are met
        if round_no == 1:
            todo = unread[:short]
        else:
            rate = max(acc / len(done), 0.2) if done else 1.0
            todo = unread[:math.ceil(short * 1.3 / rate)]
        pos = B.positions(t["docket"])
        cs = B.comments(t["docket"])
        head = f"## {target}, {t['docket']} ({len(todo)} comments"
        head += ")" if round_no == 1 else (f"; all {len(todo)} unread, in rank order)" if len(todo) == len(unread)
                                            else f"; stop once you have accepted {short})")
        lines += [head, ""]
        if round_no > 1 and len(todo) == len(unread):        # the target's last comments: show the fallback rule
            fb = cfg["distinct_fallback_n"] - 1
            lines += [f"Accepted so far: {acc}. Read in order and stop at the first of these:", "",
                      f"- you have accepted {short} here ({need} in all): DISTINCT runs at n = 20;",
                      f"- the accepts here plus the comments still unread below fall short of {short}: DISTINCT "
                      f"falls back to n = 10 for this target"
                      + (f", and you need only {fb - acc} accept{'s' if fb - acc > 1 else ''} here in all (stop once you have them)."
                         if fb > acc else "; its nine are already met, so you can stop there."), ""]
        lines += [f"**P ({t['position']}): {pos[t['position']]['label']}**", "",
                  "Other target positions in this docket (reject if endorsed):", ""]
        for x in sorted((x for x in B.targets() if x["docket"] == t["docket"] and x["target"] != target),
                        key=lambda x: x["target"]):
            lines.append(f"- {x['target']} ({x['position']}): {pos[x['position']]['label']}")
        lines.append("")
        for i in todo:
            n += 1
            text = re.sub(r"\s+", " ", cs[i]["text"]).strip()
            lines += [f"### {n}. {i} ({target}, {cs[i]['words']} words)", "", f"> {text}", "", "Verdict: ", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def record(path: Path, by: str) -> dict:
    """Store verdicts from a filled packet, marked by who made them; earlier verdicts are never overwritten."""
    if by not in B.BY:
        raise SystemExit(f"--by must be one of {sorted(B.BY)}")
    chk = checks()
    owner = {i: t for t, ids in pools().items() for i in ids}
    dk = {t["target"]: t["docket"] for t in B.targets()}
    today = f"{datetime.now(timezone.utc):%Y-%m-%d}"
    new = 0
    for cid, (verdict, reason) in B.read_packet(path).items():
        if cid not in owner:
            raise SystemExit(f"{cid}: not an eligible supporter for any target")
        if cid in chk:
            if chk[cid]["verdict"] != verdict:
                raise SystemExit(f"{cid}: already recorded as {chk[cid]['verdict']}; edit {CHECKS} by hand to change it")
            continue
        if verdict == "reject" and not reason:
            raise SystemExit(f"{cid}: a rejection needs a reason (supporter-rule.md item 5)")
        chk[cid] = {"docket": dk[owner[cid]], "target": owner[cid], "verdict": verdict, "reason": reason,
                    "read_on": today, "by": B.BY[by]}
        new += 1
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKS.write_text(json.dumps(dict(sorted(chk.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"new": new, "total": len(chk)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["packet", "record", "status", "freeze"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--target", action="append", help="packet: only these targets (repeatable)")
    ap.add_argument("--name", help="packet/record: file name in the run folder")
    ap.add_argument("--by", choices=sorted(B.BY), help="record (required): who made the verdicts")
    a = ap.parse_args(argv)
    if a.command == "packet":
        print(packet(a.target, a.round, a.name))
    elif a.command == "record":
        if not a.by:
            ap.error("record needs --by author or --by ai-review")
        name = a.name or ("supporter-review.md" if a.round == 1 else f"supporter-review-{a.round}.md")
        print(json.dumps(record(B.RUN / name, a.by)))
    elif a.command == "freeze":
        print(json.dumps(freeze()))
    else:
        for s in status():
            print(json.dumps(s))
    return 0
