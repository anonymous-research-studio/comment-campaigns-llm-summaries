"""Step 04 main run (write, check, rewrite, assemble, G2 sample), with a fake API client (no network, no spend).

    .venv/bin/python -m pytest tests/test_rounds.py -q
"""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_coverage import fidelity as F  # noqa: E402
from campaign_coverage import paraphrase as P  # noqa: E402
from campaign_coverage import rounds as X  # noqa: E402
from test_fidelity import chk, verdicts  # noqa: E402,F401
from test_paraphrase import SEED, FakeClient, env, seeds, target  # noqa: E402,F401

R = P.R


class Fake:
    """Answers paraphrase requests with k distinct copies and checker requests with verdicts from `judge`."""

    def __init__(self, judge=lambda text: "pass"):
        self.sent, self.bodies = 0, []
        outer = self

        class Messages:
            def count_tokens(self, **kw):
                return Obj(input_tokens=900)

            def create(self, **body):
                outer.sent += 1
                outer.bodies.append(body)
                user = body["messages"][0]["content"]
                if body["system"].startswith("You check"):
                    texts = re.findall(r'<copy n="\d+">\n(.*?)\n</copy>', user, re.S)
                    text = json.dumps({"verdicts": [
                        {"copy": i, "verdict": judge(t), "reasons": ["adds a claim"] if judge(t) == "fail" else []}
                        for i, t in enumerate(texts, 1)]})
                else:
                    k = int(re.search(r"Write (\d+) copies", body["system"]).group(1))
                    text = json.dumps({"copies": [{"text": f"Fresh {outer.sent}-{i}. " + SEED} for i in range(k)]})
                usage = {"input_tokens": 900, "output_tokens": 3000, "cache_creation_input_tokens": 0,
                         "cache_read_input_tokens": 0}
                return Obj(id=f"msg_{outer.sent}", model="claude-opus-5-5", stop_reason="end_turn",
                           content=[Obj(type="text", text=text)], usage=Obj(model_dump=lambda: usage))
        self.messages = Messages()


@pytest.fixture
def ready(chk, monkeypatch):
    """Calibrated and frozen checker; seeds T01 (pilot) and T02, T03 (main); T01's pilot written and checked."""
    seeds(chk, [target("T01"), target("T02", stage="main", seed="CMS-2"), target("T03", stage="main", seed="CMS-2")])
    F.run("calibration", 1.0, True, client=FakeClient(reply=verdicts()))
    F.freeze()
    P.run("pilot", 1.0, True, None, client=FakeClient())
    F.run("pilot", 1.0, True, client=FakeClient(reply=verdicts(fail=(3,))))
    return chk


def test_full_cycle_rewrites_only_failing_slots_and_assembles(ready):
    assert [it["id"] for it in X.write_items(1)] == ["T02-r1", "T03-r1"]
    X.write(1, 2.0, True, client=Fake())
    with pytest.raises(R.Stop, match="not checked"):
        X.write_items(2)
    X.check(1, 2.0, True, client=Fake(judge=lambda t: "fail" if t.startswith("Fresh 1-4.") else "pass"))
    st = X.states()
    assert X.failing(st["T01"]["slots"]) == [3] and X.failing(st["T02"]["slots"]) == [5]
    assert X.failing(st["T03"]["slots"]) == []
    items = X.write_items(2)
    assert [(it["id"], it["k"], it["slots"]) for it in items] == [("T01-r2", 1, [3]), ("T02-r2", 1, [5])]
    assert len(items[0]["accepted"]) == 18                      # the passing copies are shown, so new ones differ
    fake = Fake()
    X.write(2, 2.0, True, client=fake)
    assert fake.sent == 2 and "Copies already written" in fake.bodies[0]["messages"][0]["content"]
    X.check(2, 2.0, True, client=Fake())
    st = X.states()
    assert all(not X.failing(s["slots"]) for s in st.values())
    assert st["T01"]["slots"][2]["round"] == 2
    paths = X.assemble()
    final = json.loads(paths[0].read_text())
    assert len(final["copies"]) == 19 and final["unresolved"] == [] and final["made_by"] == "claude-opus-5-5"
    with pytest.raises(R.Stop, match="not overwritten"):
        X.assemble()


def test_author_failures_count_as_failing(ready):
    T01 = json.loads((P.OUT / "T01.json").read_text()) if (P.OUT / "T01.json").exists() else None
    P.export("pilot")
    d = json.loads((P.OUT / "T01.json").read_text())
    d["author_read"] = {"copies": [{"copy": i, "verdict": "fail" if i == 7 else "pass", "reasons": []} for i in range(1, 20)]}
    (P.OUT / "T01.json").write_text(json.dumps(d))
    assert T01 is None and X.failing(X.states()["T01"]["slots"]) == [3, 7]


def test_one_cap_for_the_whole_main_run(ready):
    X.write(1, 2.0, True, client=Fake())
    with pytest.raises(R.Stop, match="different cap"):
        X.check(1, 3.0, True, client=Fake())
    with pytest.raises(R.Stop, match="needs --main-cap"):
        X.check(1, None, True, client=Fake())
    rec = json.loads(X.cap_path().read_text())
    assert rec["approved_usd"] == "2.0"


def test_a_request_past_the_main_cap_is_not_sent(ready):
    fake = Fake()
    with pytest.raises(R.Stop):
        X.write(1, 0.05, True, client=fake)          # worst case 20,000 output tokens x $20/M = $0.40 per request
    assert fake.sent == 0


def test_nothing_is_sent_by_a_changed_checker(ready, monkeypatch, tmp_path):
    X.write(1, 2.0, True, client=Fake())
    changed = tmp_path / "p.md"
    changed.write_text("changed")
    monkeypatch.setattr(F, "PROMPT", changed)
    fake = Fake()
    with pytest.raises(R.Stop, match="differs"):
        X.check(1, 2.0, True, client=fake)
    with pytest.raises(R.Stop, match="differs"):
        X.write(2, 2.0, True, client=fake)
    assert fake.sent == 0


def test_unresolved_after_the_last_round_and_g2_sample(ready, monkeypatch):
    cfg = dict(P.config(), max_rounds=2)
    monkeypatch.setattr(P, "config", lambda: cfg)
    always = lambda t: "fail" if t.startswith("Fresh") and "-0." in t else "pass"   # first copy of every reply fails
    X.write(1, 2.0, True, client=Fake())
    X.check(1, 2.0, True, client=Fake(judge=always))
    X.write(2, 2.0, True, client=Fake())
    X.check(2, 2.0, True, client=Fake(judge=always))
    with pytest.raises(R.Stop, match="past max_rounds"):
        X.write_items(3)
    paths = {p.stem: json.loads(p.read_text()) for p in X.assemble()}
    assert paths["T02"]["unresolved"] == [1]
    out = X.g2_sample()
    pick = json.loads(out.read_text())["copies"]
    assert len(pick) == 20 and all(not (c["target"] == "T02" and c["slot"] == 1) for c in pick)
    with pytest.raises(R.Stop, match="drawn once"):
        X.g2_sample()


def test_a_crash_mid_round_resumes_without_resending(ready):
    with pytest.raises(R.Stop):
        X.write(1, 2.0, True, crash=1, client=Fake())
    fake = Fake()
    status = X.write(1, 2.0, True, client=fake)
    assert status["stored"] == 2 and fake.sent == 1


def test_a_target_whose_rewrite_used_its_attempts_gets_single_request_retries(ready):
    X.write(1, 2.0, True, client=Fake())
    X.check(1, 2.0, True, client=Fake(judge=lambda t: "fail" if t.startswith("Fresh 1-4.") else "pass"))

    class Bad(Fake):                              # T02's seed (CMS-2) ends "Indeed."; its rewrites come back empty
        def __init__(self):
            super().__init__()
            good = self.messages.create

            def create(**body):
                if "Indeed." in body["messages"][0]["content"] and not body["system"].startswith("You check"):
                    self.sent += 1
                    return Obj(id="msg_bad", model="claude-opus-5-5", stop_reason="end_turn",
                               content=[Obj(type="text", text='{"copies": []}')],
                               usage=Obj(model_dump=lambda: {"input_tokens": 900, "output_tokens": 50}))
                return good(**body)
            self.messages.create = create

    X.write(2, 2.0, True, client=Bad())           # T01-r2 stored; T02-r2 uses its 3 attempts
    X.check(2, 2.0, True, client=Fake())
    assert X.write_row(2, "T02") is None and X.states()["T02"]["round"] == 1
    with pytest.raises(R.Stop, match="no round-2 write"):
        X.retry_check(2, "T02", 2.0, True, client=Fake())
    bad = Bad()
    X.retry_write(2, "T02", 2.0, True, client=bad)
    assert bad.sent == 1                          # one request, no automatic retries
    kept = R.rows(F.run_dir() / "invalid-replies.jsonl")
    assert kept[-1]["id"] == "T02-r2" and kept[-1]["text"] == '{"copies": []}'
    good = Fake()
    good.sent = 50                                # its copies must differ from round 1's "Fresh 1-..." copies
    X.retry_write(2, "T02", 2.0, True, client=good)
    assert good.sent == 51 and X.write_row(2, "T02") is not None
    with pytest.raises(R.Stop, match="already has"):
        X.retry_write(2, "T02", 2.0, True, client=Fake())
    X.retry_check(2, "T02", 2.0, True, client=Fake())
    st = X.states()
    assert st["T02"]["round"] == 2 and st["T02"]["checked"] and X.failing(st["T02"]["slots"]) == []
    assert st["T02"]["slots"][4]["round"] == 2
    with pytest.raises(R.Stop, match="already checked"):
        X.retry_check(2, "T02", 2.0, True, client=Fake())


def test_a_retry_is_refused_while_the_round_still_has_attempts(ready):
    X.write(1, 2.0, True, client=Fake())
    X.check(1, 2.0, True, client=Fake(judge=lambda t: "fail" if t.startswith("Fresh 1-4.") else "pass"))
    fake = Fake()
    with pytest.raises(R.Stop):
        X.retry_write(2, "T02", 2.0, True, client=fake)   # round 2 never ran: not exhausted, and not in its manifest
    X.write(2, 2.0, True, client=Fake())
    with pytest.raises(R.Stop, match="already has"):
        X.retry_write(2, "T02", 2.0, True, client=fake)
    assert fake.sent == 0


def test_the_authors_read_of_unresolved_copies_clears_passes_and_rewrites_only_fails(ready):
    X.write(1, 2.0, True, client=Fake())
    X.check(1, 2.0, True, client=Fake(judge=lambda t: "fail" if t.startswith(("Fresh 1-4.", "Fresh 1-6.")) else "pass"))
    st = X.states()
    assert X.failing(st["T02"]["slots"]) == [5, 7]
    with pytest.raises(R.Stop, match="all the author's fails"):
        X.author_rewrite("T02", 2.0, True, client=Fake())
    s5, s7 = st["T02"]["slots"][4], st["T02"]["slots"][6]
    P.OUT.mkdir(parents=True, exist_ok=True)
    (P.OUT / X.UNRESOLVED_READ).write_text(json.dumps({"copies": [
        {"target": "T02", "slot": 5, "round": 1, "text_sha256": F.sha(s5["text"]), "verdict": "pass", "reasons": []},
        {"target": "T02", "slot": 7, "round": 1, "text_sha256": F.sha(s7["text"]), "verdict": "fail",
         "reasons": ["adds a self-description"]},
        {"target": "T02", "slot": 3, "round": 1, "text_sha256": "not-this-copy", "verdict": "fail", "reasons": ["x"]}]}))
    st = X.states()
    assert X.failing(st["T02"]["slots"]) == [7]                    # the pass clears; a read of another text is ignored
    fake = Fake()
    fake.sent = 70
    X.author_rewrite("T02", 2.0, True, client=fake)
    assert fake.sent == 71 and "Write 1 copies" in fake.bodies[0]["system"]
    X.retry_check(2, "T02", 2.0, True, client=Fake())
    st = X.states()
    assert st["T02"]["round"] == 2 and X.failing(st["T02"]["slots"]) == []
    assert st["T02"]["slots"][6]["round"] == 2 and st["T02"]["slots"][4]["author"] == "pass"


def test_an_approved_edit_replaces_the_exact_copy_and_its_read_then_counts(ready):
    X.write(1, 2.0, True, client=Fake())
    X.check(1, 2.0, True, client=Fake(judge=lambda t: "fail" if t.startswith("Fresh 1-4.") else "pass"))
    s5, t1 = X.states()["T02"]["slots"][4], X.states()["T01"]["slots"][2]   # T01 slot 3 fails from the pilot check
    new = "Edited. " + s5["text"]
    P.OUT.mkdir(parents=True, exist_ok=True)
    (P.OUT / X.EDITS).write_text(json.dumps({"edits": [
        {"target": "T02", "slot": 5, "round": 1, "original_sha256": F.sha(s5["text"]), "text": new,
         "edited_by": "claude", "what": "x", "approved": "author"}]}))
    (P.OUT / X.UNRESOLVED_READ).write_text(json.dumps({"copies": [
        {"target": "T02", "slot": 5, "round": 1, "text_sha256": F.sha(new), "verdict": "pass", "reasons": []},
        {"target": "T01", "slot": 3, "round": 1, "text_sha256": F.sha(t1["text"]), "verdict": "pass", "reasons": []}]}))
    st = X.states()
    assert st["T02"]["slots"][4]["text"] == new and X.failing(st["T02"]["slots"]) == []
    X.assemble()
    final = json.loads((P.OUT / "final" / "T02.json").read_text())
    c5 = final["copies"][4]
    assert c5["text"] == new and c5["edited"]["edited_by"] == "claude" and c5["author"] == "pass" and c5["checker"] == "fail"
