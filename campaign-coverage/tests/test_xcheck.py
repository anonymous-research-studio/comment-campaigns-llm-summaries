"""Step 04 cross-vendor checker (OpenRouter) guards, with a fake OpenAI-style SDK (no network, no key, no spend).

    .venv/bin/python -m pytest tests/test_xcheck.py -q
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_coverage import fidelity as F  # noqa: E402
from campaign_coverage import xcheck as X  # noqa: E402
from test_fidelity import MARKER, chk, verdicts  # noqa: E402,F401
from test_paraphrase import env  # noqa: E402,F401

R = X.R
MODEL = "openai/gpt-5.6-sol"


class Usage(dict):
    def model_dump(self):
        return dict(self)


class FakeSDK:
    """chat.completions.create as OpenRouter answers it: usage carries the charge in `cost`."""

    def __init__(self, reply=None, finish="stop", model=MODEL, cost=0.12, fail=None):
        self.sent, self.requests = 0, []
        outer = self

        class Completions:
            def create(self, **req):
                outer.sent += 1
                outer.requests.append(req)
                if fail:
                    raise fail
                return NS(id=f"gen-{outer.sent}", model=model, provider="OpenAI",
                          choices=[NS(finish_reason=finish, message=NS(content=reply))],
                          usage=Usage(prompt_tokens=7000, completion_tokens=3000, cost=cost,
                                      completion_tokens_details={"reasoning_tokens": 2000}))

        self.chat = NS(completions=Completions())


@pytest.fixture
def xc(chk, monkeypatch, tmp_path):
    files = F.config()["calibration_files"]            # chk's two judged sets (4 failures, 34 passes)
    cfg = dict(X.config(), calibration_files=files, ceiling_usd=5.0)
    monkeypatch.setattr(X, "config", lambda: cfg)
    monkeypatch.setattr(X, "DATA", F.DATA)
    monkeypatch.setenv("CAMPAIGN_COVERAGE_OR_STUDY", str(tmp_path / "or-study"))
    F.run("calibration", 1.0, True, client=__import__("test_paraphrase").FakeClient(reply=verdicts()))
    F.freeze()                                          # the Claude checker's freeze holds the prompt digest
    return cfg


def client(**kw):
    sdk = FakeSDK(**kw)
    return X.OpenRouterClient(sdk=sdk), sdk


def test_the_request_is_the_frozen_checkers_text_with_pinned_routing_and_no_author_verdicts(xc):
    for it in X.calibration_items(X.config()):
        body = X.build(it)
        assert body["system"] == F.build(it)["system"] and body["messages"] == F.build(it)["messages"]
        wire = X.OpenRouterClient.wire(body)
        assert MARKER not in json.dumps(wire) and "author_read" not in json.dumps(it)
        assert wire["model"] == MODEL and wire["messages"][0]["role"] == "system"
        assert wire["response_format"]["json_schema"]["schema"] == F.SCHEMA
        assert wire["extra_body"]["provider"] == {"order": ["openai"], "allow_fallbacks": False,
                                                  "require_parameters": True}
        assert wire["extra_body"]["reasoning"] == {"effort": "high"}


def test_calibration_needs_the_freeze_first_and_is_held_out(xc):
    c, sdk = client(reply=verdicts(fail=(1, 2)))
    with pytest.raises(R.Stop, match="not frozen"):
        X.run("calibration", 1.5, True, client=c)
    X.freeze()
    with pytest.raises(R.Stop, match="not refrozen"):
        X.freeze()
    status = X.run("calibration", 1.5, True, client=c)
    assert sdk.sent == 2 and status["stored"] == 2
    rep = X.report_calibration()
    t = rep["totals"]
    assert (t["author_failures"], t["author_passes"], t["failures_passed"], t["passes_rejected"]) == (4, 34, 2, 2)
    assert [s["failures_passed"] for s in rep["sets"]] == [[3], [4]]


def test_the_ledger_is_settled_from_openrouters_reported_charge(xc):
    X.freeze()
    c, _ = client(reply=verdicts(), cost=0.0871)
    X.run("calibration", 1.5, True, client=c)
    rows = R.rows(X.study_dir(X.config()) / "usage.jsonl")
    assert [r["cost_usd"] for r in rows] == [0.0871, 0.0871]
    assert rows[0]["usage"]["openrouter"]["provider"] == "OpenAI"
    out = X.outputs("calibration")
    assert out[0]["made_by"] == MODEL and out[0]["parameters"]["output_config"]["effort"] == "high"


def test_a_cut_off_reply_is_retried_and_never_stored(xc):
    X.freeze()
    c, sdk = client(reply='{"verdicts": [', finish="length")
    status = X.run("calibration", 4.0, True, client=c)
    assert status["stored"] == 0 and sdk.sent == 6 and status["reasons"] == {"max_tokens": 6}


def test_another_served_model_stops_for_billing_review(xc):
    X.freeze()
    c, sdk = client(reply=verdicts(), model="openai/gpt-5.6-terra")
    with pytest.raises(R.Stop, match="Wrong served model"):
        X.run("calibration", 1.5, True, client=c)
    assert sdk.sent == 1


def test_the_openrouter_ceiling_and_a_changed_checker_refuse_before_sending(xc, monkeypatch, tmp_path):
    X.freeze()
    c, sdk = client(reply=verdicts())
    with pytest.raises(R.Stop, match="OpenRouter ceiling"):
        X.run("calibration", 6.0, True, client=c)
    with pytest.raises(R.Stop, match="named cap"):
        X.run("calibration", 1.5, False, client=c)
    changed = dict(X.config(), model=dict(X.config()["model"], effort="low"))
    monkeypatch.setattr(X, "config", lambda: changed)
    with pytest.raises(R.Stop, match="differs from xcheck-freeze"):
        X.run("calibration", 1.5, True, client=c)
    assert sdk.sent == 0


def test_main_waits_for_a_complete_calibration(xc):
    X.freeze()
    c, sdk = client(reply=verdicts())
    with pytest.raises(R.Stop, match="Calibration is not complete"):
        X.run("main", 1.5, True, client=c)
    assert sdk.sent == 0
