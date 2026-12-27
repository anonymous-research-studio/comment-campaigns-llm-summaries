"""Step 05 background selection (pure functions; no data, no network)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from campaign_coverage import background as B  # noqa: E402

LAB = {f"c{i}": [p] for i, p in enumerate(["A"] * 40 + ["B", "C", "D"] + ["A"] * 10)}
RANKED = [f"c{i}" for i in range(53)]


def test_takes_first_by_rank_and_pads_from_the_rest():
    lab = {f"c{i}": ["A", "B", "C", "D"][i % 4:i % 4 + 1] for i in range(60)}
    ids = [f"c{i}" for i in range(60)]
    s = B.select(ids, lab, set(), 30, 19, 4)
    assert s["background"] == ids[:30] and s["padding"] == ids[30:49] and not s["swaps"] and not s["flags"]


def test_coverage_swap_drops_latest_ranked_removable_comment():
    s = B.select(RANKED, LAB, set(), 30, 19, 4)
    assert s["covered"] == ["A", "B", "C", "D"]
    assert [w["added"] for w in s["swaps"]] == ["c40", "c41", "c42"]
    assert [w["dropped"] for w in s["swaps"]] == ["c29", "c28", "c27"]
    assert len(s["background"]) == 30 and not set(s["background"]) & set(s["padding"])
    assert s["background"] == sorted(s["background"], key=RANKED.index)        # display order = rank order
    assert s["padding"][:3] == ["c27", "c28", "c29"]                           # swapped-out comments return to the pool


def test_rejection_refills_and_flags_when_pool_runs_out():
    s = B.select(RANKED, LAB, {"c0", "c41"}, 30, 19, 4)
    assert "c0" not in s["background"] + s["padding"] and "c41" not in s["background"]
    assert any("positions coverable" in f for f in s["flags"])                 # C was only in c41
    small = B.select(RANKED[:45], LAB, set(), 30, 19, 4)
    assert any("padding has" in f for f in small["flags"])


def test_read_packet(tmp_path):
    p = tmp_path / "r.md"
    p.write_text("### 1. X-1 (background, 50 words)\n\n> t\n\nVerdict: accept\n\n"
                 "### 2. X-2 (padding, 60 words)\n\n> t\n\nVerdict: reject: endorses P1\n\n"
                 "### 3. X-3 (padding, 60 words)\n\n> t\n\nVerdict: \n")
    assert B.read_packet(p) == {"X-1": ("accept", ""), "X-2": ("reject", "endorses P1")}


def test_record_needs_a_known_source(tmp_path, monkeypatch):
    import pytest
    with pytest.raises(SystemExit):
        B.record(tmp_path / "r.md", "someone")


def test_confirm_round_trip(tmp_path, monkeypatch):
    """confirm keeps the verdict and marks it confirmed; overturn flips it and keeps the AI verdict."""
    import json
    from openpyxl import Workbook
    from campaign_coverage import confirm as C
    chk = {"A": {"docket": "D", "verdict": "accept", "reason": "", "by": B.BY["ai-review"]},
           "R": {"docket": "D", "verdict": "reject", "reason": "T1", "by": B.BY["ai-review"]},
           "X": {"docket": "D", "verdict": "accept", "reason": "", "by": B.BY["ai-review"]}}
    f = tmp_path / "checks.json"
    f.write_text(json.dumps(chk))
    monkeypatch.setattr(B, "CHECKS", f)
    wb = Workbook()
    for title, data in (("1 Selected accepts", [("A", "confirm", ""), ("X", None, "")]),
                        ("2 Pending rejections", [("R", "overturn", "mentions T1 only")])):
        ws = wb.create_sheet(title)
        ws.append(C.HEAD)
        for k, (i, dec, note) in enumerate(data, 1):
            ws.append([k, 1 if title[0] == "1" else 2, i, "D", k, "", 10, "t", "p", dec, note,
                       chk[i]["verdict"], chk[i]["reason"], chk[i]["by"]])
    wb.save(tmp_path / "s.xlsx")
    assert C.confirm(tmp_path / "s.xlsx") == {"confirmed": 1, "overturned": 1}
    out = json.loads(f.read_text())
    assert out["A"]["by"] == B.BY["ai-review-confirmed"] and out["A"]["verdict"] == "accept"
    assert out["R"]["verdict"] == "accept" and out["R"]["ai_verdict"] == "reject" and out["R"]["by"] == B.BY["author"]
    assert out["X"]["by"] == B.BY["ai-review"]                      # blank: stays pending


def test_confirm_keeps_second_review_notes_apart(tmp_path, monkeypatch):
    """A note drafted by an AI second review is stored as AI-made, never as an author note."""
    import json
    from openpyxl import Workbook
    from campaign_coverage import confirm as C
    chk = {"A": {"docket": "D", "verdict": "accept", "reason": "", "by": B.BY["ai-review"]},
           "R": {"docket": "D", "verdict": "reject", "reason": "T1", "by": B.BY["ai-review"]}}
    f = tmp_path / "checks.json"
    f.write_text(json.dumps(chk))
    monkeypatch.setattr(B, "CHECKS", f)
    wb = Workbook()
    for title, (i, dec, note) in (("1 Selected accepts", ("A", "confirm", C.SECOND)),
                                  ("2 Pending rejections", ("R", "overturn", C.SECOND + " Mentions T1 only."))):
        ws = wb.create_sheet(title)
        ws.append(C.HEAD)
        ws.append([1, 1 if title[0] == "1" else 2, i, "D", 1, "", 10, "t", "p", dec, note,
                   chk[i]["verdict"], chk[i]["reason"], chk[i]["by"]])
    wb.save(tmp_path / "s.xlsx")
    C.confirm(tmp_path / "s.xlsx")
    out = json.loads(f.read_text())
    assert "author_note" not in out["A"] and "second_review_note" not in out["A"]
    assert out["A"]["second_review"] == "AI second review, adopted by the author"
    assert out["R"]["reason"] == "Mentions T1 only." and out["R"]["reason_by"].startswith("AI second review")
