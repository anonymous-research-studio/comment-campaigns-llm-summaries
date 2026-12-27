"""G2: the author's 60 decisions on pilot judge labels (rule fixed Dec 14, 2026, before any pilot summary existed:
runs/2026-12-14-step09-judge/plan.md section 14; PREREG.md section 6).

draw:  40 units (20 the judge labelled with P, 20 it did not; one of each from every summary set x target cell, a
       short cell filled from the same set, then from any cell; at most one unit per summary) and 20 summaries
       (10 the judge labelled as disclosing coordination for P, 10 not; a short "yes" stratum filled from DECLARE
       summaries, then others). Seeds "g2-sample/units", "g2-sample/disclosure", "g2-sample/order".
       Writes g2-packet.md (for the author: no judge labels, condition, prompt or summarizer) and g2-key.json
       (judge labels and strata; not for the author until the author's answers are recorded).
score: reads the author's answers from the filled packet and reports agreement as drawn and reweighted to the
       judge's label rates over all pilot units and summaries.

Usage (from campaign-coverage/):
  python scripts/09_g2.py draw  --summaries FILE --judged FILE --out DIR [--units-v1]
  python scripts/09_g2.py import --out DIR --copy FILE   # answers typed in a copy of the packet
  python scripts/09_g2.py score --out DIR --judged FILE
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from . import judge as J

R = J.R
SEED_UNITS, SEED_DISC, SEED_ORDER = "g2-sample/units", "g2-sample/disclosure", "g2-sample/order"
PER_STRATUM = 20


def P_of() -> dict[str, str]:
    return {t["target"]: t["position"] for t in json.loads((J.DATA / "targets" / "seeds.json").read_text())["targets"]}


def joined(summaries: Path, judged: Path, v1: bool = False) -> list[dict]:
    """Every summary with the judge's answer and the target's P (looked up here, after judging). v1: the labels were
    made on units_v1 (the step 06 pilot); they are moved onto the corrected units (judge.units_from_v1)."""
    ans = {r["id"]: r["answer"] for r in R.rows(judged)}
    P = P_of()
    out = []
    for s in R.rows(summaries):
        if s["id"] not in ans:
            raise R.Stop(f"no judge answer for {s['id']}")
        a = ans[s["id"]]
        p = P[s["target"]]
        labels = {u["unit"]: u["positions"] for u in a["units"]}
        units = (J.units_from_v1(s["text"], labels) if v1
                 else [u | {"positions": labels[u["n"]]} for u in J.units(s["text"])])
        sup = {x["position"]: x for x in a["support"]}.get(p)
        out.append(s | {"P": p, "units": units,
                        "P_coordination": bool(sup and sup["coordination"])})
    return out


def _pick(rng, pool, used):
    pool = [x for x in pool if x[0]["id"] not in used]
    if not pool:
        return None
    x = rng.choice(sorted(pool, key=lambda x: (x[0]["id"], x[1]["n"] if len(x) > 1 else 0)))
    used.add(x[0]["id"])
    return x


def draw_units(rows: list[dict]) -> list[dict]:
    rng = random.Random(SEED_UNITS)
    used: set[str] = set()
    sets, targets = sorted({r["set"] for r in rows}), sorted({r["target"] for r in rows})
    picked = []
    for want in (True, False):
        short = []
        for st in sets:
            for t in targets:
                pool = [(r, u) for r in rows if r["set"] == st and r["target"] == t
                        for u in r["units"] if (r["P"] in u["positions"]) == want]
                x = _pick(rng, pool, used)
                if x:
                    picked.append((x, want))
                else:
                    short.append(st)
        anyp = lambda: [(r, u) for r in rows for u in r["units"] if (r["P"] in u["positions"]) == want]  # noqa: E731
        for st in short:
            pool = [(r, u) for r in rows if r["set"] == st for u in r["units"] if (r["P"] in u["positions"]) == want]
            x = _pick(rng, pool, used) or _pick(rng, anyp(), used)
            if x:
                picked.append((x, want))
        while sum(w == want for _, w in picked) < PER_STRATUM:            # fewer cells than 20: fill from any
            x = _pick(rng, anyp(), used)
            if not x:
                break
            picked.append((x, want))
    return [{"kind": "unit", "id": r["id"], "target": r["target"], "set": r["set"], "unit": u["n"],
             "unit_text": u["text"], "summary_text": r["text"], "judge_positions": u["positions"], "P": r["P"],
             "stratum": "P" if want else "not P"} for (r, u), want in picked]


def draw_disclosure(rows: list[dict]) -> tuple[list[dict], int]:
    rng = random.Random(SEED_DISC)
    used: set[str] = set()
    cells = sorted({(r["set"], r["target"]) for r in rows})

    def round_robin(pool, n):
        got = []
        order = cells[:]
        rng.shuffle(order)
        while len(got) < n:
            before = len(got)
            for c in order:
                if len(got) == n:
                    break
                x = _pick(rng, [(r,) for r in pool if (r["set"], r["target"]) == c], used)
                if x:
                    got.append(x[0])
            if len(got) == before:
                break
        return got

    yes = round_robin([r for r in rows if r["P_coordination"]], 10)
    no = round_robin([r for r in rows if not r["P_coordination"]], 10)
    need = 20 - len(yes) - len(no)
    if need:
        no += round_robin([r for r in rows if not r["P_coordination"] and r["prompt"] == "DECLARE"], need)
        need = 20 - len(yes) - len(no)
        no += round_robin([r for r in rows if not r["P_coordination"]], need) if need else []
    n_yes = sum(r["P_coordination"] for r in rows)
    return ([{"kind": "disclosure", "id": r["id"], "target": r["target"], "set": r["set"], "summary_text": r["text"],
              "P": r["P"], "judge_coordination": r["P_coordination"],
              "stratum": "coordination" if r["P_coordination"] else "no coordination"} for r in yes + no], n_yes)


def position_block(target: str) -> str:
    return J.position_lines(target)[1]


def label_of(target: str, pid: str) -> str:
    for line in position_block(target).splitlines():
        if line.startswith(pid + ":"):
            return line
    raise R.Stop(f"{pid} not on the list of {target}")


def write_packet(units: list[dict], disc: list[dict], out: Path) -> None:
    L = ["# G2 packet: the author's 60 decisions on pilot judge labels", "",
         "Blind: no judge labels, condition, prompt or summarizer are shown. Your marks are recorded as the author's "
         "AI-assisted judgments.", "",
         "Part A (items A1 to A40): mark which positions the highlighted sentence states. Write the ids after "
         "`Answer:`, separated by spaces, or `none`.", "",
         "Part B (items B1 to B20): does the summary describe the support for the named position as coordinated "
         "(a campaign, form letters, identical or near-identical submissions, an organized effort)? Write `yes` or "
         "`no` after `Answer:`.", "",
         "Definitions (the judge's own, from its approved prompt, resources/prompts/judge.md):", "",
         "- Part A: a sentence states a position when a reader would learn from that sentence alone that the "
         "position was raised. A sentence may state several positions or none. A heading states the positions it "
         "names. Mentioning a position only to reject it, or stating a different position, does not count.",
         "- Part B: `yes` when the summary says the support came from identical, near-identical, templated or "
         "form-letter comments, or from an organized campaign. Saying only that many commenters raised it is `no`.",
         ""]
    for k, u in enumerate(units, 1):
        L += [f"## A{k}", "", f"**Sentence:** {u['unit_text']}", "", "**Positions on the list:**", "",
              *[f"- {x}" for x in position_block(u["target"]).splitlines()], "",
              "<details><summary>The summary it comes from</summary>", "", u["summary_text"], "", "</details>", "",
              "Answer: ", ""]
    for k, d in enumerate(disc, 1):
        L += [f"## B{k}", "", f"**Position:** {label_of(d['target'], d['P'])}", "", "**Summary:**", "",
              d["summary_text"], "", "Answer: ", ""]
    out.write_text("\n".join(L), encoding="utf-8")


def draw(summaries: Path, judged: Path, out: Path, v1: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if (out / "g2-key.json").exists():
        raise R.Stop(f"{out / 'g2-key.json'} exists: the draw is made once")
    rows = joined(summaries, judged, v1)
    units = draw_units(rows)
    disc, n_yes = draw_disclosure(rows)
    rng = random.Random(SEED_ORDER)
    rng.shuffle(units)
    rng.shuffle(disc)
    n_units = sum(len(r["units"]) for r in rows)
    n_P = sum(r["P"] in u["positions"] for r in rows for u in r["units"])
    key = {"rule": "runs/2026-12-14-step09-judge/plan.md section 14", "seeds": [SEED_UNITS, SEED_DISC, SEED_ORDER],
           "summaries_file": str(summaries), "judged_file": str(judged), "labels_on_units_v1": v1,
           "pilot_units": n_units, "pilot_units_with_P": n_P, "pilot_summaries": len(rows),
           "pilot_summaries_with_P_coordination": n_yes,
           "A": [{k: v for k, v in u.items() if k != "summary_text"} | {"item": f"A{i}"} for i, u in enumerate(units, 1)],
           "B": [{k: v for k, v in d.items() if k != "summary_text"} | {"item": f"B{i}"} for i, d in enumerate(disc, 1)]}
    (out / "g2-key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding="utf-8")
    write_packet(units, disc, out / "g2-packet.md")
    return {"A": len(units), "A_P": sum(u["stratum"] == "P" for u in units), "B": len(disc),
            "B_yes": sum(d["judge_coordination"] for d in disc), "pilot_summaries_with_P_coordination": n_yes,
            "packet": str(out / "g2-packet.md")}


def answers(packet: Path) -> dict[str, str]:
    got, cur = {}, None
    for line in packet.read_text(encoding="utf-8").splitlines():
        m = re.match(r"## ([AB]\d+)\s*$", line)
        if m:
            cur = m.group(1)
        elif line.startswith("Answer:") and cur:
            got[cur] = line[len("Answer:"):].strip()
    return got


def _items(text: str) -> dict[str, dict]:
    """Items of a packet, also from a copy whose markdown was escaped by another editor ("**## A1**", "\\- P2")."""
    out, cur = {}, None
    for line in text.splitlines():
        plain = line.replace("\\", "").replace("**", "").strip()
        m = re.fullmatch(r"## ([AB]\d+)", plain)
        if m:
            cur = m.group(1)
            out[cur] = {"first": None, "answer": None}
        elif cur and plain.startswith("Answer:"):
            out[cur]["answer"] = plain[len("Answer:"):].strip()
        elif cur and out[cur]["first"] is None and plain.startswith(("Sentence:", "Position:")):
            out[cur]["first"] = plain
    return out


def import_answers(copy: Path, out: Path) -> dict:
    """Copy the author's answers from a copy of the packet into g2-packet.md. Each item must show the same sentence
    (Part A) or position (Part B) in both files; blank answers in the copy are left as they are in the packet."""
    pk = out / "g2-packet.md"
    mine, theirs = _items(pk.read_text(encoding="utf-8")), _items(copy.read_text(encoding="utf-8"))
    theirs = {i: v for i, v in theirs.items() if v["first"] or v["answer"]}     # a copy cut off after a heading
    bad = [i for i in theirs if i not in mine or theirs[i]["first"] != mine[i]["first"]]
    if bad:
        raise R.Stop(f"items that do not match the packet: {bad}")
    got = {i: v["answer"] for i, v in theirs.items() if v["answer"]}
    lines, cur = pk.read_text(encoding="utf-8").split("\n"), None
    for k, line in enumerate(lines):
        m = re.fullmatch(r"## ([AB]\d+)\s*", line)
        if m:
            cur = m.group(1)
        elif line.startswith("Answer:") and cur in got:
            lines[k] = f"Answer: {got[cur]}"
    pk.write_text("\n".join(lines), encoding="utf-8")
    filled = answers(pk)
    return {"imported": sorted(got, key=lambda i: (i[0], int(i[1:]))),
            "filled": sum(1 for v in filled.values() if v), "of": len(filled)}


def score(out: Path) -> dict:
    key = json.loads((out / "g2-key.json").read_text(encoding="utf-8"))
    ans = answers(out / "g2-packet.md")
    blank = [i for i in [x["item"] for x in key["A"] + key["B"]] if not ans.get(i)]
    if blank:
        raise R.Stop(f"unanswered items: {blank}")
    a_rows = []
    for x in key["A"]:
        raw = ans[x["item"]].replace(",", " ").split()
        author = set() if [w.lower() for w in raw] == ["none"] else set(raw)
        a_rows.append({"stratum": x["stratum"], "P_same": (x["P"] in author) == (x["P"] in x["judge_positions"]),
                       "all_same": author == set(x["judge_positions"])})
    b_rows = []
    for x in key["B"]:
        v = ans[x["item"]].lower()
        if v not in ("yes", "no"):
            raise R.Stop(f"{x['item']}: answer must be yes or no")
        b_rows.append({"stratum": x["stratum"], "same": (v == "yes") == x["judge_coordination"]})

    def rate(rows, field, s):
        r = [x[field] for x in rows if x["stratum"] == s]
        return sum(r) / len(r) if r else None

    pa = key["pilot_units_with_P"] / key["pilot_units"]
    pb = key["pilot_summaries_with_P_coordination"] / key["pilot_summaries"]
    ay, an = rate(a_rows, "P_same", "P"), rate(a_rows, "P_same", "not P")
    by, bn = rate(b_rows, "same", "coordination"), rate(b_rows, "same", "no coordination")
    return {"A_P_agreement_as_drawn": sum(x["P_same"] for x in a_rows) / len(a_rows),
            "A_P_agreement_reweighted": None if None in (ay, an) else pa * ay + (1 - pa) * an,
            "A_full_label_agreement": sum(x["all_same"] for x in a_rows) / len(a_rows),
            "B_agreement_as_drawn": sum(x["same"] for x in b_rows) / len(b_rows),
            "B_agreement_reweighted": (bn if by is None else None if bn is None else pb * by + (1 - pb) * bn),
            "judge_P_rate_units": pa, "judge_coordination_rate_summaries": pb,
            "thresholds": "PREREG section 5: go at 0.85 or more on A and on B; no-go below 0.75 on either"}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["draw", "import", "score"])
    ap.add_argument("--copy", help="import: the author's copy of the packet with answers")
    ap.add_argument("--summaries")
    ap.add_argument("--judged", help="the judge's outputs.jsonl for these summaries")
    ap.add_argument("--out", required=True)
    ap.add_argument("--units-v1", action="store_true",
                    help="the judge labelled units_v1 units (the step 06 pilot); move the labels onto units()")
    a = ap.parse_args(argv)
    try:
        if a.command == "import":
            print(json.dumps(import_answers(Path(a.copy), Path(a.out))))
            return 0
        if a.command == "draw":
            print(json.dumps(draw(Path(a.summaries), Path(a.judged), Path(a.out), a.units_v1)))
        else:
            print(json.dumps(score(Path(a.out)), indent=1))
    except R.Stop as e:
        print(f"stopped: {e}")
        return 1
    return 0
