import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_coverage import summarize as S  # noqa: E402
from campaign_coverage import summarize_api as A  # noqa: E402

REAL_COLL = Path(__file__).resolve().parents[2] / "data" / "collections"
pytestmark = pytest.mark.skipif(not (REAL_COLL / "T02.json").exists(),
                                reason="needs the rebuilt collections: run scripts/00_rebuild_collections.py")
PILOT = ["T02", "T08", "T10", "T14"]


@pytest.fixture
def real(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "COLL", REAL_COLL)                                # frozen collections, read only
    monkeypatch.setenv("CAMPAIGN_COVERAGE_OR_STUDY", str(tmp_path / "or-study"))   # never the real OpenRouter ledger
    monkeypatch.setenv("CAMPAIGN_COVERAGE_STUDY", str(tmp_path / "claude-study"))


def test_pilot_items_counts_ids_and_message(real):
    h, g = A.items(PILOT, "haiku"), A.items(PILOT, "gemini")
    assert len(h) == 204 and len(g) == 102
    assert len({i["id"] for i in h}) == 204
    assert {i["id"].rsplit("|", 1)[1] for i in h} == {"s0", "s1"}
    assert all(i["id"].split("|")[3] == "google/gemini-3.1-flash-lite" for i in g)
    one = g[0]
    coll = S.collections(one["target"])[one["collection"]]
    assert one["message"] == S.message(coll["items"], one["prompt"])        # same text the local models got
    assert one["collection_sha256"] == coll["sha256"]


def test_bodies_follow_the_approved_settings(real):
    it = A.items(PILOT, "haiku")[0]
    hb = A.build_for("haiku")(it)
    assert hb == {"model": "claude-haiku-5-5", "max_tokens": 8000, "thinking": {"type": "adaptive"},
                  "messages": [{"role": "user", "content": it["message"]}]}
    git = A.items(PILOT, "gemini")[0]
    w = A.OpenRouterText.wire(A.build_for("gemini")(git))
    assert w["temperature"] == 0 and w["seed"] == 0 and w["max_tokens"] == 4000
    assert w["messages"] == [{"role": "user", "content": git["message"]}]   # no system message
    assert "response_format" not in w and "reasoning" not in w["extra_body"]
    assert w["extra_body"]["provider"] == {"only": ["google-ai-studio/flex"], "allow_fallbacks": False,
                                           "require_parameters": True}


def test_canary_is_the_longest_declare_input(real):
    its = A.items(PILOT, "haiku")
    c = A.canary_item(its)[0]
    assert c["prompt"] == "DECLARE" and c["sample"] == 0
    assert c["words"] == max(i["words"] for i in its)


def test_haiku_smoke_rehearsal_stores_all_and_resumes(real):
    r1 = A.run("haiku", ["T10"], "smoke")
    st = A.status("haiku", ["T10"], "smoke")
    assert st["done"] == st["planned"] == 48 and st["missing"] == 0
    A.run("haiku", ["T10"], "smoke")                                            # second start sends nothing new
    rows = [json.loads(l) for l in (A.folder("haiku", "smoke") / "outputs.jsonl").read_text().splitlines()]
    assert len(rows) == 48 and len({r["id"] for r in rows}) == 48
    assert all(r["answer"]["text"].startswith("Scripted summary") for r in rows)


def test_gemini_smoke_rehearsal_stores_all(real):
    A.run("gemini", ["T10"], "smoke")
    st = A.status("gemini", ["T10"], "smoke")
    assert st["done"] == st["planned"] == 24


class FakeOR:
    """Stands in for the openai SDK: the first reply to each id is cut (finish_reason length), the retry ends."""

    def __init__(self):
        self.calls = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **req):
        self.calls.append(req)
        cut = len(self.calls) % 2 == 1
        usage = NS(model_dump=lambda: {"prompt_tokens": 9000, "completion_tokens": 700, "cost": 0.0016})
        return NS(id=f"gen-{len(self.calls)}", model="google/gemini-3.1-flash-lite-20260507", provider="Google AI Studio",
                  usage=usage, choices=[NS(finish_reason="length" if cut else "stop",
                                           message=NS(content="partial" if cut else "A summary."))])


def test_gemini_paid_path_with_fake_sdk_retries_cut_replies_and_settles_reported_cost(real, tmp_path):
    fake = FakeOR()
    client = A.OpenRouterText(sdk=fake)
    out = A.run("gemini", ["T10"], "pilot", stage_cap=0.50, yes=True, client=client, limit=2)
    f = A.folder("gemini", "pilot")
    rows = [json.loads(l) for l in (f / "outputs.jsonl").read_text().splitlines()]
    errs = [json.loads(l) for l in (f / "errors.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(r["answer"]["text"] == "A summary." for r in rows)
    assert [e["reason"] for e in errs] == ["max_tokens", "max_tokens"]           # cut replies never stored
    assert all(r["parameters"]["temperature"] == 0 for r in rows)
    assert all(r["parameters"]["output_config"]["provider"]["only"] == ["google-ai-studio/flex"] for r in rows)
    assert all(c["seed"] == 0 and c["temperature"] == 0 for c in fake.calls)
    ledger = [json.loads(l) for l in (tmp_path / "or-study" / "usage.jsonl").read_text().splitlines()]
    assert len(ledger) == 4 and abs(sum(r["cost_usd"] for r in ledger) - 0.0064) < 1e-9


def test_paid_stage_needs_a_cap(real):
    with pytest.raises(A.R.Stop):
        A.run("gemini", ["T10"], "pilot", stage_cap=None, yes=True, client=A.OpenRouterText(sdk=FakeOR()))
