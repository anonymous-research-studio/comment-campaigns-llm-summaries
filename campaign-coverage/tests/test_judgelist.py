import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_coverage import background as B, judgelist as J, supporters as S  # noqa: E402


def setup(monkeypatch, tmp_path, sup_labels):
    targets = [{"target": "T1", "docket": "D", "position": "P1", "seed_id": "s1"},
               {"target": "T2", "docket": "D", "position": "P2", "seed_id": "s2"}]
    (tmp_path / "bg").mkdir()
    (tmp_path / "bg" / "frozen.json").write_text(json.dumps(
        {"D": {"background": ["b1", "b2"], "padding": ["p1"], "padded_arm": True}}))
    (tmp_path / "positions" / "D").mkdir(parents=True)
    (tmp_path / "positions" / "D" / "positions.json").write_text(json.dumps(
        {"checked_by_author": "2026-12-10",
         "positions": [{"id": f"P{k}", "label": f"label {k}"} for k in range(1, 12)]}))
    lab = {"s1": ["P1"], "s2": ["P2"], "b1": ["P10", "P3"], "b2": ["P4"], "p1": ["P9"], "u1": ["P1"]} | sup_labels
    monkeypatch.setattr(B, "OUT", tmp_path / "bg")
    monkeypatch.setattr(B, "DATA", tmp_path)
    monkeypatch.setattr(B, "targets", lambda: targets)
    monkeypatch.setattr(B, "labels", lambda: lab)
    monkeypatch.setattr(S, "frozen", lambda: {"T1": {"supporters": ["u1", "u2"], "n_distinct": 10},
                                              "T2": {"supporters": [], "n_distinct": 10}})
    monkeypatch.setattr(J, "OUT", tmp_path / "judge")
    monkeypatch.setattr(J, "FROZEN", tmp_path / "judge" / "position-lists.json")


def test_union_of_background_padding_seed_and_supporters_in_id_order(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path, {"u2": ["P1", "P6"]})
    v = J.build()["T1"]
    assert [p["id"] for p in v["positions"]] == ["P1", "P3", "P4", "P6", "P9", "P10"]   # numeric, not string, order
    assert v["labeled_on"]["P6"] == {"distinct_supporters": 1} and v["labeled_on"]["P9"] == {"padding": 1}
    assert v["other_targets_on_list"] == [] and v["absent_targets"] == ["T2"]


def test_other_target_label_joins_list_and_drops_absence_claim(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path, {"u2": ["P1", "P2"]})
    v = J.build()["T1"]
    assert "P2" in [p["id"] for p in v["positions"]]
    assert v["other_targets_on_list"] == ["T2"] and v["absent_targets"] == []


def test_freeze_never_rewrites_and_refuses_unknown_labels(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path, {"u2": ["P1"]})
    assert J.freeze()["frozen_now"] == ["T1", "T2"]
    B.labels()["u2"].append("P6")
    assert J.freeze()["frozen_now"] == [] and "P6" not in [p["id"] for p in J.frozen()["T1"]["positions"]]
    B.labels()["u2"].append("P99")
    with pytest.raises(SystemExit):
        J.build()
