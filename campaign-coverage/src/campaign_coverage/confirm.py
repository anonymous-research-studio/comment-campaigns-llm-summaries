"""Step 05, part 2: the author's confirmation of AI-review verdicts, and freezing each docket's background.

Free: no model calls. Approved by the author, Dec 11, 2026 (runs/2026-12-11-step05-items/background-rule.md).

  sheet    write confirmation-<n>.xlsx: section 1 = selected accepts awaiting confirmation (background, and padding
           where the padded arm runs); section 2 = pending rejections in dockets whose pool is exhausted (an overturn
           there can change the selection). The recorded verdict columns are grouped and hidden, so the comment is
           read first.
  confirm  read the author's decisions from a filled sheet. confirm keeps the verdict and marks it "AI review,
           confirmed by the author"; overturn flips it and marks it as the author's own verdict, keeping the AI
           verdict alongside. Blank rows stay in their current provenance category.
  freeze   write data/background/frozen.json for every docket whose selected comments are all author-confirmed and
           whose 30-comment background covers the minimum number of positions. Frozen dockets are never rewritten.

Selection is rerun from the frozen ranks after every confirm, so an overturned rejection can change which comments
are selected; a later sheet lists any newly selected comments still awaiting confirmation.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from . import background as B

FROZEN = B.OUT / "frozen.json"
HEAD = ["Row", "Section", "Comment ID", "Docket", "Rank", "Current role", "Words", "Comment text",
        "Docket target positions (reject if endorsed)", "Decision (confirm / overturn)", "Author note",
        "Recorded verdict", "Recorded reason", "Recorded by"]
HIDDEN = ("L", "N")              # recorded verdict, reason and source: grouped and hidden until expanded
DECISION, NOTE = 10, 11          # 1-based column numbers


def frozen() -> dict:
    return json.loads(FROZEN.read_text(encoding="utf-8")) if FROZEN.exists() else {}


def target_text(docket: str) -> str:
    pos = B.positions(docket)
    return "\n".join(f"{t['target']} ({t['position']}): {pos[t['position']]['label']}"
                     for t in sorted((t for t in B.targets() if t["docket"] == docket), key=lambda t: t["target"]))


def rows() -> tuple[list[dict], list[dict]]:
    lab = B.labels()
    chk = B.checks()
    done = frozen()
    accepts, rejections = [], []
    for d in B.dockets():
        if d in done:
            continue
        s = B.build(d, lab)
        cs = B.comments(d)
        role = {i: "background" for i in s["background"]} | {i: "padding" for i in s["padding"]}
        for i in sorted(s["unconfirmed"], key=s["rank"].get):
            accepts.append({"id": i, "docket": d, "rank": s["rank"][i], "role": role[i], "c": cs[i], "v": chk[i]})
        if s["padding_infeasible"]:
            pend = [i for i in s["rank"] if chk.get(i, {}).get("verdict") == "reject"
                    and chk[i]["by"] not in B.CONFIRMED]
            for i in sorted(pend, key=s["rank"].get):
                rejections.append({"id": i, "docket": d, "rank": s["rank"][i], "role": "rejected (pool exhausted)",
                                   "c": cs[i], "v": chk[i]})
    return accepts, rejections


def sheet() -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    accepts, rejections = rows()
    n = 1 + sum(1 for _ in B.RUN.glob("confirmation-*.xlsx"))
    path = B.RUN / f"confirmation-{n}.xlsx"
    wb = Workbook()
    info = wb.active
    info.title = "Read me"
    lines = [
        f"Confirmation sheet {n} ({datetime.now(timezone.utc):%b %d, %Y}). Rule: background-rule.md.",
        "",
        "Each row is a real public comment with a verdict made by AI review, pending your confirmation.",
        "Read the comment against the docket's four target positions, then type confirm or overturn in the "
        "Decision column (a drop-down is provided). Blank rows stay pending.",
        "The recorded verdict, reason and source are in hidden columns L to N: click the + above column K, or "
        "unhide L:N, after you have read the comment.",
        "",
        f"Section 1 ({len(accepts)} rows): selected comments recorded as accept. confirm = the comment endorses "
        "none of the four target positions. overturn = it does; give the reason in Author note (required).",
        f"Section 2 ({len(rejections)} rows): rejections in dockets whose pool is exhausted. confirm = it endorses "
        "a target position. overturn = it does not (Author note optional). An overturn here can change which "
        "comments are selected, and can bring back the docket's padded arm.",
        "",
        "Save the file when done. Rank is the comment's 1-based position in the docket's frozen random order.",
    ]
    for k, line in enumerate(lines, 1):
        info.cell(k, 1, line).alignment = Alignment(wrap_text=True)
    info.column_dimensions["A"].width = 120
    widths = [5, 9, 22, 16, 6, 24, 7, 90, 55, 16, 40, 12, 45, 34]
    for title, data, sec in (("1 Selected accepts", accepts, 1), ("2 Pending rejections", rejections, 2)):
        ws = wb.create_sheet(title)
        ws.append(HEAD)
        for c in ws[1]:
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for k, r in enumerate(data, 1):
            ws.append([k, sec, r["id"], r["docket"], r["rank"], r["role"], r["c"]["words"], r["c"]["text"],
                       target_text(r["docket"]), None, None, r["v"]["verdict"], r["v"]["reason"], r["v"]["by"]])
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
                if isinstance(c.value, str) and c.value.startswith("="):
                    c.data_type = "s"                        # public text, never a formula
        for k, w in enumerate(widths):
            ws.column_dimensions[chr(65 + k)].width = w
        ws.column_dimensions.group(HIDDEN[0], HIDDEN[1], hidden=True, outline_level=1)
        dv = DataValidation(type="list", formula1='"confirm,overturn"', allow_blank=True)
        ws.add_data_validation(dv)
        if data:
            dv.add(f"J2:J{len(data) + 1}")
        ws.freeze_panes = "D2"
    wb.save(path)
    return path


def read_sheet(path: Path) -> list[dict]:
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    out = []
    for title in ("1 Selected accepts", "2 Pending rejections"):
        for r in wb[title].iter_rows(min_row=2, values_only=True):
            if not r or not r[2]:
                continue
            decision = (r[DECISION - 1] or "").strip().lower()
            if not decision:
                continue
            if decision not in ("confirm", "overturn"):
                raise SystemExit(f"{r[2]}: decision must be confirm or overturn, not {decision!r}")
            out.append({"id": r[2], "section": int(r[1]), "decision": decision,
                        "note": (r[NOTE - 1] or "").strip(), "verdict_shown": r[11]})
    return out


SECOND = "AI second review, pending author confirmation."   # prefix marking a decision drafted by an AI second review


def confirm(path: Path) -> dict:
    """Record the decisions in a filled sheet. A row whose note starts with SECOND was drafted by an AI second review
    and adopted by the author: its note is kept as second_review_note (AI-made), never as an author note."""
    chk = B.checks()
    today = f"{datetime.now(timezone.utc):%Y-%m-%d}"
    done = {"confirmed": 0, "overturned": 0}
    for d in read_sheet(path):
        v = chk[d["id"]]
        if v["verdict"] != d["verdict_shown"]:
            raise SystemExit(f"{d['id']}: verdict changed since the sheet was written; write a new sheet")
        if v["by"] in B.CONFIRMED:
            continue                                         # already decided; never rewritten
        note, second = d["note"], d["note"].startswith(SECOND)
        if second:
            note = note[len(SECOND):].strip()
            v.update(second_review="AI second review, adopted by the author", second_review_sheet=path.name)
        if d["decision"] == "confirm":
            v.update(by=B.BY["ai-review-confirmed"], decided_on=today)
            if note:
                v["second_review_note" if second else "author_note"] = note
            done["confirmed"] += 1
        else:
            new = "reject" if v["verdict"] == "accept" else "accept"
            if new == "reject" and not note:
                raise SystemExit(f"{d['id']}: overturning an accept needs a reason in Author note")
            v.update(ai_verdict=v["verdict"], ai_reason=v["reason"], verdict=new, reason=note,
                     by=B.BY["author"], decided_on=today)
            if second:
                v["reason_by"] = "AI second review, adopted by the author"
            done["overturned"] += 1
    B.CHECKS.write_text(json.dumps(dict(sorted(chk.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return done


def freeze() -> dict:
    lab = B.labels()
    out = frozen()
    newly = []
    for d in B.dockets():
        if d in out:
            continue
        s = B.build(d, lab)
        if not s["final"]:
            continue
        out[d] = {"background": s["background"], "padding": s["padding"] or None,
                  "padded_arm": not s["padding_infeasible"], "covered_positions": s["covered"],
                  "frozen_on": f"{datetime.now(timezone.utc):%Y-%m-%d}",
                  "note": "background in display (rank) order; every comment author-confirmed"}
        newly.append(d)
    if newly:
        FROZEN.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"frozen_now": newly, "frozen_total": sorted(out)}
