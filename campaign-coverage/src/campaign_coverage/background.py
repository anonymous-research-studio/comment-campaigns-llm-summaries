"""Step 05, part 1: each docket's background (30 comments) and padding (19 comments), and the author's check.

Implements the background rule approved by the author on Dec 11, 2026 (runs/2026-12-11-step05-items/background-rule.md).
Free: no model calls.

Selection is a pure function of (the eligible pool, the recorded rank, the author's rejections), so rerunning after
new verdicts reproduces every earlier choice that a rejection did not touch:

  1. eligible: usable, distinct_ok, at least one step 03 label (AI-made), none of them one of the docket's four
     target positions, not a seed, 25 to 400 words;
  2. rank: random.Random("step05-background-<docket>").shuffle of the eligible ids sorted;
  3. background: the first 30 non-rejected ids by rank; while fewer than 4 positions are covered, add the first unused
     id that carries an uncovered label and drop the latest-ranked retained id whose removal keeps every covered
     position covered;
  4. padding: the first 19 unused non-rejected ids by rank.

A docket is flagged if it cannot supply 30 + 19 accepted comments or 4 covered positions.

Usage (from campaign-coverage/):
  python scripts/05_background.py packet     # write the review packet for every selected comment not yet checked
  python scripts/05_background.py packet --round 2 [--docket D ...]   # refills: unread comments in rank order
  python scripts/05_background.py record --by author|ai-review [--round N] [--name F]   # store filled verdicts
  python scripts/05_background.py status     # counts, coverage and flags per docket
  python scripts/05_background.py sheet      # confirmation sheet (src/campaign_coverage/confirm.py)
  python scripts/05_background.py confirm --name confirmation-<n>.xlsx   # store the author's decisions
  python scripts/05_background.py freeze     # freeze every docket whose selection is fully author-confirmed
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from .paths import CLEAN, CONFIG, DATA, RESULTS, ROOT

LABELS = RESULTS / "positions" / "assign.claude-haiku-5-5.jsonl"
SEEDS = DATA / "targets" / "seeds.json"
OUT = DATA / "background"
CHECKS = OUT / "checks.json"   # {comment_id: {"docket", "verdict": "accept"|"reject", "reason", "read_on", "by"}}
RUN = ROOT.parent / "runs" / "2026-12-11-step05-items"


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["step05"]


def labels() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            L = json.loads(line)["labels"]
            out.update(json.loads(L) if isinstance(L, str) else L)
    return out


def targets() -> list[dict]:
    return json.loads(SEEDS.read_text(encoding="utf-8"))["targets"]


def dockets() -> list[str]:
    return sorted({t["docket"] for t in targets()})


def positions(docket: str) -> dict[str, dict]:
    p = json.loads((DATA / "positions" / docket / "positions.json").read_text(encoding="utf-8"))
    return {x["id"]: x for x in p["positions"]}


def comments(docket: str) -> dict[str, dict]:
    path = CLEAN / docket / "comments.jsonl"
    return {c["id"]: c for c in map(json.loads, filter(str.strip, path.read_text(encoding="utf-8").split("\n")))}


def eligible(docket: str, lab: dict, c: dict | None = None) -> list[str]:
    cfg = config()
    lo, hi = cfg["background_words"]
    ts = [t for t in targets() if t["docket"] == docket]
    tp = {t["position"] for t in ts}
    seeds = {t["seed_id"] for t in targets()}
    out = []
    for cid, row in (c or comments(docket)).items():
        L = lab.get(cid) or []
        if (row["usable"] and row["distinct_ok"] and L and not set(L) & tp and cid not in seeds
                and lo <= row["words"] <= hi):
            out.append(cid)
    return sorted(out)


def rank(docket: str, ids: list[str]) -> list[str]:
    order = sorted(ids)
    random.Random(config()["seed_background"].replace("<docket>", docket)).shuffle(order)
    return order


def select(ranked: list[str], lab: dict, rejected: set[str], size: int, pad: int, min_pos: int) -> dict:
    pool = [i for i in ranked if i not in rejected]
    rank_of = {i: k for k, i in enumerate(ranked)}
    kept = pool[:size]
    swaps = []
    flags = []

    def covered(ids):
        return {p for i in ids for p in lab[i]}

    while len(covered(kept)) < min_pos:
        cov = covered(kept)
        add = next((i for i in pool if i not in kept and set(lab[i]) - cov), None)
        if add is None:
            flags.append(f"only {len(cov)} positions coverable")
            break
        drop = next((i for i in sorted(kept, key=rank_of.get, reverse=True)
                     if cov <= covered([k for k in kept if k != i])), None)
        if drop is None:
            flags.append("no retained comment can be swapped without losing coverage")
            break
        kept = [k for k in kept if k != drop] + [add]
        swaps.append({"added": add, "dropped": drop})
    kept.sort(key=rank_of.get)                                  # display order = rank order
    rest = [i for i in pool if i not in kept]
    padding = rest[:pad]
    if len(kept) < size:
        flags.append(f"background has {len(kept)} of {size}")
    if len(padding) < pad:
        flags.append(f"padding has {len(padding)} of {pad}")
    return {"background": kept, "padding": padding, "swaps": swaps, "covered": sorted(covered(kept)),
            "spare": len(rest) - len(padding), "flags": flags}


BY = {"author": "author (AI-assisted judgment)", "ai-review": "AI review, pending author confirmation",
      "ai-review-confirmed": "AI review, confirmed by the author"}
CONFIRMED = {BY["author"], BY["ai-review-confirmed"]}


def checks() -> dict:
    return json.loads(CHECKS.read_text(encoding="utf-8")) if CHECKS.exists() else {}


def build(docket: str, lab: dict | None = None) -> dict:
    cfg = config()
    lab = lab or labels()
    ranked = rank(docket, eligible(docket, lab))
    chk = checks()
    rejected = {i for i, v in chk.items() if v["verdict"] == "reject"}
    s = select(ranked, lab, rejected, cfg["background_size"], cfg["padding_size"], cfg["background_min_positions"])
    total_accepted = sum(1 for i in ranked if chk.get(i, {}).get("verdict") == "accept")
    unread = sum(1 for i in ranked if i not in chk)
    size = cfg["background_size"] + cfg["padding_size"]
    # Author's decision, Dec 11, 2026: the padded arm is dropped for a docket only once accepted + unread < 49;
    # the background (30, four positions) must still be met, or the docket is flagged separately.
    s["padding_infeasible"] = total_accepted + unread < size
    s["background_infeasible"] = total_accepted + unread < cfg["background_size"]
    if s["padding_infeasible"]:
        s["padding"] = []                                   # no padded arm for this docket's targets
        s["flags"] = [f for f in s["flags"] if not f.startswith("padding has")]
    chosen = s["background"] + s["padding"]
    s["unchecked"] = [i for i in chosen if i not in chk]
    s["accepted"] = sum(1 for i in chosen if chk.get(i, {}).get("verdict") == "accept")
    s["unconfirmed"] = [i for i in chosen if i in chk and chk[i]["by"] not in CONFIRMED]
    s["rank"] = {i: k + 1 for k, i in enumerate(ranked)}   # 1-based position in the frozen order
    s["final"] = not s["unchecked"] and not s["unconfirmed"] and not s["flags"]
    s.update(docket=docket, eligible=len(ranked), rejected=len(rejected & set(ranked)),
             total_accepted=total_accepted, unread=unread)
    return s


def packet(only: list[str] | None = None, round_no: int = 1, read_all: bool = False, name: str | None = None) -> Path:
    """Write the review packet. Round 1 lists the selected comments. Later rounds list every docket's unread eligible
    comments in rank order, enough that the expected accepts (at the docket's rejection rate so far) cover the shortfall
    with a 30% margin; the author reads in order and stops once the docket's shortfall is accepted. Because selection
    takes accepted comments by rank, reading ahead never changes which comments are chosen."""
    lab = labels()
    chk = checks()
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / (name or ("background-review.md" if round_no == 1 else f"background-review-{round_no}.md"))
    lines = [f"# Background and padding check, round {round_no} ({datetime.now(timezone.utc):%b %d, %Y})", "",
             "Rule: background-rule.md item 5. Each comment is a real public comment. The AI labels that selected "
             "it are not shown.", "",
             "Reject a comment if it endorses any of the docket's four target positions listed, including implicitly "
             "or alongside another position. Mentioning, quoting or arguing against a target does not by itself count.",
             "", 'Mark each "Verdict:" line accept, or reject: <reason>. Then save the file or paste it in chat.', ""]
    if round_no > 1 and not read_all:
        lines += ["Read each docket's comments in order and stop once you have accepted the number shown for it. "
                  "Comments after that point can stay blank.", ""]
    n = 0
    size = config()["background_size"] + config()["padding_size"]
    for d in dockets():
        if only and d not in only:
            continue
        s = build(d, lab)
        ranked = rank(d, eligible(d, lab))
        if round_no == 1:
            todo = s["unchecked"]
        else:
            done = [i for i in ranked if i in chk]
            acc = sum(chk[i]["verdict"] == "accept" for i in done)
            need = size - acc
            if need <= 0:
                continue
            accept_rate = max(acc / len(done), 0.2) if done else 1.0
            unread = [i for i in ranked if i not in chk]
            todo = unread if read_all else unread[:math.ceil(need * 1.3 / accept_rate)]
        whole_pool = round_no > 1 and len(todo) == len(unread)   # the docket's last comments: show the fallback rule
        if not todo:
            continue
        pos = positions(d)
        cs = comments(d)
        role = {i: "background" for i in s["background"]} | {i: "padding" for i in s["padding"]}
        head = f"## {d} ({len(todo)} comments"
        if round_no == 1:
            head += ")"
        elif whole_pool:
            short = config()["background_size"] - acc
            head += "; all unread comments, in rank order)"
        else:
            head += f"; stop once you have accepted {need})"
        lines += [head, ""]
        if whole_pool:
            lines += [f"Accepted so far: {acc}. Read in order and stop at the first of these:", "",
                      f"- you have accepted {need} here (49 in all): the padded arm runs for this docket;",
                      f"- the accepts here plus the comments still unread below fall short of {need}: the padded "
                      f"arm is dropped for this docket's targets"
                      + (f", and you need only {short} accepts here in all for its 30-comment background "
                         f"(stop once you have them)." if short > 0 else
                         "; its 30-comment background is already met, so you can stop there."), ""]
        lines += ["**Target positions (reject if endorsed):**", ""]
        for t in sorted((t for t in targets() if t["docket"] == d), key=lambda t: t["target"]):
            p = pos[t["position"]]
            lines.append(f"- {t['target']} ({p['id']}): {p['label']}")
        lines.append("")
        for i in todo:
            n += 1
            text = re.sub(r"\s+", " ", cs[i]["text"]).strip()
            tag = role.get(i, "candidate") if round_no == 1 else "candidate"
            lines += [f"### {n}. {i} ({tag}, {cs[i]['words']} words)", "", f"> {text}", "", "Verdict: ", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def read_packet(path: Path) -> dict:
    """Parse filled verdicts from a packet into {comment_id: (verdict, reason)}; blank verdicts are skipped."""
    out, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"### \d+\. (\S+) \(", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"Verdict:\s*(accept|reject)\s*:?\s*(.*)$", line.strip(), re.I)
        if cur and m:
            out[cur] = (m.group(1).lower(), m.group(2).strip())
            cur = None
    return out


def record(path: Path, by: str) -> dict:
    """Store verdicts from a filled packet, marked by who made them (BY): the author's own read, or an AI review the
    author has not yet confirmed. Earlier verdicts are never overwritten."""
    if by not in BY:
        raise SystemExit(f"--by must be one of {sorted(BY)}")
    chk = checks()
    owner = {i: d for d in dockets() for i in comments(d)}
    today = f"{datetime.now(timezone.utc):%Y-%m-%d}"
    new = 0
    for cid, (verdict, reason) in read_packet(path).items():
        if cid in chk:
            if chk[cid]["verdict"] != verdict:
                raise SystemExit(f"{cid}: already recorded as {chk[cid]['verdict']}; edit {CHECKS} by hand to change it")
            continue
        if verdict == "reject" and not reason:
            raise SystemExit(f"{cid}: a rejection needs a reason (background-rule.md item 5)")
        chk[cid] = {"docket": owner[cid], "verdict": verdict, "reason": reason, "read_on": today,
                    "by": BY[by]}
        new += 1
    OUT.mkdir(parents=True, exist_ok=True)
    CHECKS.write_text(json.dumps(dict(sorted(chk.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"new": new, "total": len(chk)}


def status() -> list[dict]:
    lab = labels()
    return [{k: v for k, v in build(d, lab).items() if k not in ("background", "padding", "rank")} for d in dockets()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["packet", "record", "status", "sheet", "confirm", "freeze"])
    ap.add_argument("--round", type=int, default=1, help="packet/record: review round (1 = the first packet)")
    ap.add_argument("--docket", action="append", help="packet: only these dockets (repeatable)")
    ap.add_argument("--all", action="store_true", help="packet: list every unread comment in rank order")
    ap.add_argument("--name", help="packet/record: file name in the run folder")
    ap.add_argument("--by", choices=sorted(BY), help="record (required): who made the verdicts")
    a = ap.parse_args(argv)
    name = a.name or ("background-review.md" if a.round == 1 else f"background-review-{a.round}.md")
    if a.command == "packet":
        print(packet(a.docket, a.round, a.all, a.name))
    elif a.command == "record":
        if not a.by:
            ap.error("record needs --by author or --by ai-review")
        print(json.dumps(record(RUN / name, a.by)))
    elif a.command in ("sheet", "confirm", "freeze"):
        from . import confirm as C
        if a.command == "sheet":
            print(C.sheet())
        elif a.command == "confirm":
            if not a.name:
                ap.error("confirm needs --name confirmation-<n>.xlsx")
            print(json.dumps(C.confirm(RUN / a.name)))
        else:
            print(json.dumps(C.freeze()))
    else:
        for s in status():
            print(json.dumps(s))
    return 0
