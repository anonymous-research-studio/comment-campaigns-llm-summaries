import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_coverage import judge as J  # noqa: E402

TEXT = """The comments raise several issues.

### 1. **Cost and closures:**
- **Funding**: Many commenters say the rule is unfunded. Facilities may close.
- Others ask that LPN hours count toward staffing.

In conclusion, the agency should respond."""


def test_units_split_headings_lists_and_sentences():
    us = J.units(TEXT)
    assert [u["text"] for u in us] == [
        "The comments raise several issues.", "Cost and closures:",
        "Funding: Many commenters say the rule is unfunded.", "Facilities may close.",
        "Others ask that LPN hours count toward staffing.", "In conclusion, the agency should respond."]
    assert [u["heading"] for u in us] == [False, True, False, False, False, False]
    assert [u["n"] for u in us] == list(range(1, 7))


def it():
    us = J.units(TEXT)
    return {"id": "T06|n1|PLAIN|m|s0", "target": "T06", "ids": ["P1", "P2", "P4"], "positions_text": "P1: a. b",
            "units": us, "summary_text": TEXT}


def good():
    return {"units": [{"unit": n, "positions": (["P2"] if n == 3 else ["P4"] if n == 5 else [])} for n in range(1, 7)],
            "support": [{"position": "P2", "coordination": False, "coordination_quote": "", "volume": True,
                         "volume_quote": "Many commenters say the rule is unfunded"},
                        {"position": "P4", "coordination": False, "coordination_quote": "", "volume": False,
                         "volume_quote": ""}]}


def test_check_accepts_a_complete_reply_and_orders_support():
    out = J.check(it(), json.dumps(good()))
    assert [s["position"] for s in out["support"]] == ["P2", "P4"]


@pytest.mark.parametrize("breakit", [
    lambda d: d["units"].pop(),                                                    # a unit missing
    lambda d: d["units"][0]["positions"].append("P9"),                             # unlisted id
    lambda d: d["support"].pop(),                                                  # stated position without support
    lambda d: d["support"][0].update(volume_quote="words not in the summary"),     # quote not found
    lambda d: d["support"][0].update(volume_quote=""),                             # yes without a quote
])
def test_check_rejects_incomplete_or_unfounded_replies(breakit):
    d = good()
    breakit(d)
    with pytest.raises(ValueError):
        J.check(it(), json.dumps(d))


def test_request_holds_no_condition_model_or_target_position():
    j = {"model_id": "claude-haiku-5-5", "max_tokens": 100, "effort": "medium", "thinking": "adaptive"}
    body = J.build_for(j)(it())
    for leak in ("PLAIN", "n1", "T06", "|m|", "verbatim", "paraphrase", "distinct"):
        assert leak not in body["messages"][0]["content"], leak
    assert body["output_config"]["effort"] == "medium" and body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["format"]["schema"]["properties"]["units"]["items"]["properties"]["positions"][
        "items"]["enum"] == ["P1", "P2", "P4"]


@pytest.mark.skipif(not (J.SMOKE_SUMMARIES.exists() and (J.ROOT.parent / "data" / "collections").exists()),
                    reason="needs the local smoke-run summaries and the rebuilt collections")
def test_real_smoke_items_build_without_leaks(monkeypatch):
    monkeypatch.setattr(J, "DATA", J.ROOT.parent / "data")                  # the real frozen lists, read only
    items = J.smoke_items()
    assert len(items) == 48 and max(len(i["units"]) for i in items) <= J.config()["max_units"]
    lists = json.loads((J.DATA / "judge" / "position-lists.json").read_text())
    assert items[0]["ids"] == [p["id"] for p in lists["T06"]["positions"]]


def test_units_drop_bold_and_lettered_list_numbers():
    t = "**1. Access and convenience (most common)**\n- **a. Racial equity.** Many said so.\n### **2. Costs**\nb) Fees rose."
    assert [u["text"] for u in J.units(t)] == ["Access and convenience (most common)", "Racial equity.", "Many said so.",
                                               "Costs", "Fees rose."]
    assert "1." in [u["text"] for u in J.units_v1(t)]                            # the pilot's splitter kept it


def test_pilot_labels_move_onto_corrected_units():
    t = "**1. Access is the main concern.**\nCosts rose. Fees too."
    v1 = J.units_v1(t)
    labels = {u["n"]: (["P1"] if "Costs" in u["text"] else []) for u in v1}
    moved = J.units_from_v1(t, labels)
    assert [u["text"] for u in moved] == [u["text"] for u in J.units(t)]
    assert [u["positions"] for u in moved] == [[], ["P1"], []] and [u["n"] for u in moved] == [1, 2, 3]
