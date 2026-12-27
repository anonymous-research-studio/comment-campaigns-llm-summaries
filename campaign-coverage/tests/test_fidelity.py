"""Step 04 checker guards, with a fake API client (no network, no key, no spend).

    .venv/bin/python -m pytest tests/test_fidelity.py -q
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_coverage import fidelity as F  # noqa: E402
from campaign_coverage import paraphrase as P  # noqa: E402
from test_paraphrase import SEED, FakeClient, env, seeds, target  # noqa: E402,F401

R = F.R
MARKER = "AUTHOR-VERDICT-MARKER"


def verdicts(n=19, fail=(1, 2)):
    return json.dumps({"verdicts": [{"copy": i, "reasons": ["adds a claim"] if i in fail else [],
                                     "verdict": "fail" if i in fail else "pass"} for i in range(1, n + 1)]})


@pytest.fixture
def chk(env, monkeypatch, tmp_path):
    data = env / "data"
    files = []
    for name, fails in (("v1.json", {1, 2, 3}), ("v2.json", {4})):
        d = {"target": "T01", "docket": "CMS-2023-0144", "seed_id": "CMS-1", "prompt_version": name[:2] * 8,
             "copies": [f"Copy {i} of the seed. " + SEED for i in range(1, 20)],
             "author_read": {"copies": [{"copy": i, "verdict": "fail" if i in fails else "pass",
                                         "reasons": [MARKER] if i in fails else []} for i in range(1, 20)]}}
        (data / name).write_text(json.dumps(d))
        files.append(name)
    cfg = dict(F.config(), calibration_files=files)
    monkeypatch.setattr(F, "config", lambda: cfg)
    monkeypatch.setattr(F, "DATA", data)
    monkeypatch.setenv("CAMPAIGN_COVERAGE_CHECK_RUN_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()
    seeds(env, [target("T01")])
    P.init_ledger(P.config())
    return env


def test_reply_check_needs_one_verdict_per_copy_and_a_reason_for_each_fail():
    it = {"copies": ["a", "b", "c"]}
    assert [v["verdict"] for v in F.check(it, verdicts(3, fail=(2,)))["verdicts"]] == ["pass", "fail", "pass"]
    with pytest.raises(ValueError):
        F.check(it, verdicts(2))
    with pytest.raises(ValueError):
        F.check(it, json.dumps({"verdicts": [{"copy": 1, "reasons": [], "verdict": "fail"}] +
                                [{"copy": i, "reasons": [], "verdict": "pass"} for i in (2, 3)]}))
    with pytest.raises(ValueError):
        F.check(it, "not json")


def test_the_author_verdicts_never_reach_the_request(chk):
    for it in F.calibration_items(F.config()):
        assert MARKER not in json.dumps(F.build(it)) and MARKER not in json.dumps(it)
        assert "author_read" not in json.dumps(it)


def test_calibration_reports_both_kinds_of_disagreement_separately(chk):
    c = FakeClient(reply=verdicts(fail=(1, 2)))
    status = F.run("calibration", 1.0, True, client=c)
    assert c.sent == 2 and status["stored"] == 2
    rep = F.report_calibration()
    assert rep["author_failures"] == 4 and rep["author_passes"] == 34
    assert rep["author_failures_the_checker_passed"] == ["T01-v1v1v1v1 copy 3", "T01-v2v2v2v2 copy 4"]
    assert rep["author_passes_the_checker_rejected"] == ["T01-v2v2v2v2 copy 1", "T01-v2v2v2v2 copy 2"]


def test_freeze_order_and_seal(chk, monkeypatch, tmp_path):
    with pytest.raises(R.Stop, match="not complete"):
        F.freeze()
    F.run("calibration", 1.0, True, client=FakeClient(reply=verdicts()))
    with pytest.raises(R.Stop, match="not frozen"):
        F.run("pilot", 1.0, True, client=FakeClient(reply=verdicts()))
    F.freeze()
    with pytest.raises(R.Stop, match="not refrozen"):
        F.freeze()
    on = dict(P.config(), require_checker_freeze=True)
    monkeypatch.setattr(P, "config", lambda: on)
    P.run("pilot", 1.0, True, None, client=FakeClient())          # the paraphrase re-pilot, now allowed
    c = FakeClient(reply=verdicts(fail=(5,)))
    assert F.run("pilot", 1.0, True, client=c)["stored"] == 1 and c.sent == 1
    out = F.seal()
    assert "sha256" in out
    sealed = json.loads((tmp_path / "run" / "checker-pilot-verdicts.sealed.json").read_text())
    assert sealed["items"][0]["verdicts"][4]["verdict"] == "fail"
    with pytest.raises(R.Stop, match="not rewritten"):
        F.seal()
    changed = tmp_path / "other-prompt.md"
    changed.write_text("A different checker prompt.")
    monkeypatch.setattr(F, "PROMPT", changed)
    with pytest.raises(R.Stop, match="differs"):
        F.run("pilot", 1.0, True, client=FakeClient(reply=verdicts()))


def test_checker_spend_counts_against_the_same_ceiling(chk):
    c = FakeClient(reply=verdicts())
    with pytest.raises(R.Stop, match="ceiling"):
        F.run("calibration", 100.0, True, client=c)
    assert c.sent == 0
