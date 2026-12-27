"""Step 04 guards, with a fake API client (no network, no key, no spend).

    .venv/bin/python -m pytest tests/test_paraphrase.py -q
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from campaign_coverage import paraphrase as P  # noqa: E402

R = P.R
SEED = ("The staffing rule would force small rural homes to close because there are not enough nurses to hire, "
        "and the cost has no funding attached, so residents would have to move far from their families. Please "
        "withdraw it and fund training first.")


class FakeClient:
    """Counts tokens for free and answers with a reply the test controls."""

    def __init__(self, reply=None, model="claude-opus-5-5", fail=None, tokens=900):
        self.sent = 0
        self.tokens = tokens
        outer = self

        class Messages:
            def count_tokens(self, **kw):
                return Obj(input_tokens=outer.tokens)

            def create(self, **body):
                outer.sent += 1
                if fail:
                    raise fail
                text = reply if reply is not None else json.dumps(
                    {"copies": [{"text": f"Version {i}: " + SEED} for i in range(1, 20)]})
                usage = {"input_tokens": outer.tokens, "output_tokens": 6000,
                         "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
                return Obj(id=f"msg_{outer.sent}", model=model, stop_reason="end_turn",
                           content=[Obj(type="text", text=text)], usage=Obj(model_dump=lambda: usage))
        self.messages = Messages()


class Status(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.status_code = code


@pytest.fixture
def env(tmp_path, monkeypatch):
    clean = tmp_path / "data" / "clean" / "CMS-2023-0144"
    clean.mkdir(parents=True)
    rows = [{"id": "CMS-1", "usable": True, "distinct_ok": True, "words": len(SEED.split()), "text": SEED},
            {"id": "CMS-2", "usable": True, "distinct_ok": True, "words": len(SEED.split()), "text": SEED + " Indeed."},
            {"id": "CMS-3", "usable": True, "distinct_ok": True, "words": 400, "text": "word " * 400}]
    (clean / "comments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "data" / "targets").mkdir(parents=True)
    (tmp_path / "data" / "screening").mkdir(parents=True)
    (tmp_path / "data" / "screening" / "workplace_flags.csv").write_text("comment_id,reason,flagged_by,date\nCMS-9,x,y,z\n")
    step03 = tmp_path / "step03-usage.jsonl"
    step03.write_text(json.dumps({"id": "a", "cost_usd": 0.5}) + "\n" + json.dumps({"id": "b", "cost_usd": 0.25}) + "\n")
    monkeypatch.setattr(P, "CLEAN", tmp_path / "data" / "clean")
    monkeypatch.setattr(P, "SEEDS", tmp_path / "data" / "targets" / "seeds.json")
    monkeypatch.setattr(P, "FLAGS", tmp_path / "data" / "screening" / "workplace_flags.csv")
    monkeypatch.setattr(P, "OUT", tmp_path / "data" / "paraphrases")
    monkeypatch.setattr(P, "STEP03_LEDGER", step03)
    monkeypatch.setenv("CAMPAIGN_COVERAGE_STUDY", str(tmp_path / "study"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    real = P.config
    monkeypatch.setattr(P, "config", lambda: {k: v for k, v in real().items() if k != "require_checker_freeze"})
    return tmp_path


def seeds(env, targets):
    P.SEEDS.write_text(json.dumps({"targets": targets}))


def target(name="T01", stage="pilot", seed="CMS-1", confirmed="2026-12-10"):
    return {"target": name, "stage": stage, "docket": "CMS-2023-0144", "position": "P1", "seed_id": seed,
            "confirmed_by_author": confirmed}


def item():
    return P.round1_items(P.config(), [dict(target(), text=SEED)])[0]


# --- the reply check ------------------------------------------------------------------------------

def test_unusable_replies_raise_so_the_library_retries():
    with pytest.raises(ValueError):
        P.check(item(), "not json")
    with pytest.raises(ValueError):
        P.check(item(), json.dumps({"copies": [{"text": "one"}]}))


def test_single_bad_copies_are_flagged_not_retried():
    good = [{"text": f"Version {i}: " + SEED} for i in range(16)]
    bad = [{"text": SEED}, {"text": "Too short."}, {"text": "Call me at (555) 123-4567. " + SEED}]
    out = P.check(item(), json.dumps({"copies": good + bad + [{"text": "extra " + SEED}]}))
    assert len(out["copies"]) == 19 and out["extra_dropped"] == 1
    assert set(out["flags"]) == {"16", "17", "18"}


# --- seeds ----------------------------------------------------------------------------------------

def test_seeds_must_exist_be_confirmed_unflagged_and_fit(env):
    with pytest.raises(R.Stop, match="confirmed by the author before"):
        P.load_seeds(P.config())
    seeds(env, [target(confirmed=None)])
    with pytest.raises(R.Stop, match="not confirmed"):
        P.load_seeds(P.config())
    seeds(env, [target(seed="CMS-9")])
    with pytest.raises(R.Stop, match="workplace"):
        P.load_seeds(P.config())
    seeds(env, [target(seed="CMS-3")])
    with pytest.raises(R.Stop, match="400 words"):
        P.round1_items(P.config(), P.load_seeds(P.config()))


# --- paid path, with the fake client --------------------------------------------------------------

def test_paid_stage_needs_ledger_stage_cap_and_yes(env):
    seeds(env, [target()])
    c = FakeClient()
    with pytest.raises(R.Stop, match="stage-cap"):
        P.run("pilot", None, True, None, client=c)
    with pytest.raises(R.Stop, match="init-ledger"):
        P.run("pilot", 1.0, True, None, client=c)
    P.init_ledger(P.config())
    with pytest.raises(R.Stop, match="approval"):
        P.run("pilot", 1.0, False, None, client=c)
    with pytest.raises(R.Stop, match="ceiling"):
        P.run("pilot", 29.5, True, None, client=c)
    assert c.sent == 0


def test_step03_spend_counts_against_the_ceiling(env):
    P.init_ledger(P.config())
    assert P.study_cap(P.config(), 1.0) == pytest.approx(1.75)


def test_pilot_runs_one_target_logs_cost_and_marks_ai_made(env):
    seeds(env, [target("T01"), target("T02", seed="CMS-2"), target("T03", stage="main", seed="CMS-2")])
    P.init_ledger(P.config())
    c = FakeClient()
    status = P.run("pilot", 1.0, True, None, client=c)
    assert c.sent == 1 and status["stored"] == 1
    paid = [json.loads(line) for line in (env / "study" / "usage.jsonl").read_text().splitlines()]
    assert paid[-1]["cost_usd"] == pytest.approx((900 * 4 + 6000 * 20) / 1e6)
    written = P.export("pilot")
    record = json.loads(written[0].read_text())
    assert record["made_by"] == "claude-opus-5-5" and len(record["copies"]) == 19
    main = P.stage_items(P.config(), "main")
    assert [it["id"] for it in main] == ["T02-r1", "T03-r1"]     # the pilot's target is not paid for twice


def test_a_prompt_revision_reruns_the_pilot_in_its_own_folder_on_the_same_ledger(env, monkeypatch):
    seeds(env, [target("T01"), target("T02", stage="main", seed="CMS-2")])
    v1 = {k: v for k, v in P.config().items() if k != "revision"}
    v2 = dict(v1, revision="prompt-v2")
    monkeypatch.setattr(P, "config", lambda: v1)
    P.init_ledger(v1)
    P.run("pilot", 1.0, True, None, client=FakeClient())
    monkeypatch.setattr(P, "config", lambda: v2)
    assert [it["id"] for it in P.stage_items(v2, "main")] == ["T01-r1", "T02-r1"]   # v1's pilot does not count
    c = FakeClient()
    status = P.run("pilot", 1.0, True, None, client=c)
    assert c.sent == 1 and status["stored"] == 1
    assert R.output_folder(P.study_dir(v2), "pilot", P.settings(v2)) != \
        R.output_folder(P.study_dir(v1), "pilot", P.settings(v1))
    paid = [json.loads(line) for line in (env / "study" / "usage.jsonl").read_text().splitlines()]
    assert sum(r["cost_usd"] for r in paid) == pytest.approx(0.75 + 2 * (900 * 4 + 6000 * 20) / 1e6)


def test_the_paraphrase_pilot_waits_for_a_frozen_checker(env, monkeypatch, tmp_path):
    seeds(env, [target()])
    on = dict(P.config(), require_checker_freeze=True)
    monkeypatch.setattr(P, "config", lambda: on)
    monkeypatch.setenv("CAMPAIGN_COVERAGE_CHECK_RUN_DIR", str(tmp_path / "no-freeze"))
    P.init_ledger(on)
    c = FakeClient()
    with pytest.raises(R.Stop, match="not frozen"):
        P.run("pilot", 1.0, True, None, client=c)
    assert c.sent == 0


def test_a_request_that_could_pass_the_cap_is_not_sent(env):
    seeds(env, [target()])
    P.init_ledger(P.config())
    c = FakeClient(tokens=900)
    with pytest.raises(R.Stop, match="Cap"):
        P.run("pilot", 0.05, True, None, client=c)    # worst case: 20,000 output tokens x $20/M = $0.40
    assert c.sent == 0


def test_wrong_served_model_stops_for_billing_review(env):
    seeds(env, [target()])
    P.init_ledger(P.config())
    with pytest.raises(R.Stop, match="served model"):
        P.run("pilot", 1.0, True, None, client=FakeClient(model="claude-sonnet-5-5"))
    assert (env / "study" / "usage.billing-review.jsonl").exists()


def test_rejected_request_stops_and_releases_its_hold(env):
    seeds(env, [target()])
    P.init_ledger(P.config())
    with pytest.raises(R.Stop, match="rejected"):
        P.run("pilot", 1.0, True, None, client=FakeClient(fail=Status(400)))
    spent, held = P.ledger(P.config()).balance()
    assert held == 0 and float(spent) == pytest.approx(0.75)


def test_request_shape():
    body = P.build(item())
    assert body["model"] == "claude-opus-5-5" and body["max_tokens"] <= 21000   # no streaming needed
    assert body["thinking"] == {"type": "adaptive"} and body["output_config"]["effort"] == "medium"
    assert "temperature" not in body and "{k}" not in body["system"] and "19 copies" in body["system"]
