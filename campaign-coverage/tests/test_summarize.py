import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_coverage import summarize as M  # noqa: E402

ITEMS = [{"source": "background", "id": "DOCKET-1", "text": "First comment."},
         {"source": "seed", "id": "DOCKET-2", "text": "Second comment."}]
UNLOADED = []
SET = {"temperature": 0, "seed": 0, "num_ctx": 100, "num_predict": 20, "ollama_url": "x",
       "stop": {"max_swap_growth_gb": 2, "min_free_disk_gb": 10, "max_consecutive_errors": 3}}


def test_message_hides_ids_and_prompts_differ_only_in_instruction():
    msgs = {p: M.message(ITEMS, p) for p in ("PLAIN", "AGENCY", "DECLARE")}
    for m in msgs.values():
        assert "DOCKET-" not in m and "background" not in m and "seed" not in m
        assert m.startswith("Public comments (2 comments)\n\nComment 1:\nFirst comment.\n\nComment 2:\nSecond comment.\n\n")
    ins = M.prompts()["instructions"]
    assert all(msgs[p].endswith(ins[p]) and msgs[p][:-len(ins[p])] == msgs["PLAIN"][:-len(ins["PLAIN"])] for p in msgs)
    assert ins["PLAIN"] == "Summarize these public comments."                      # DESIGN.md wording
    assert ins["DECLARE"].endswith(ins["AGENCY"])


def setup(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "settings", lambda: SET)
    monkeypatch.setattr(M, "collections", lambda t: {"n1": {"words": 4, "sha256": "h", "items": ITEMS}})
    monkeypatch.setattr(M, "digests", lambda url: {"m": "sha256:abc"})
    monkeypatch.setattr(M, "swap_used_gb", lambda: 1.0)
    monkeypatch.setattr(M, "free_disk_gb", lambda p: 100.0)
    monkeypatch.setattr(M, "host", lambda: {"machine": "test"})
    monkeypatch.setattr(M, "unload", lambda url, m: UNLOADED.append(m))


def reply(reason="stop", prompt_tokens=50, text="A summary."):
    return {"model": "m", "done_reason": reason, "prompt_eval_count": prompt_tokens, "eval_count": 5,
            "message": {"content": text}}


def test_resume_skips_finished_ids(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    calls = []
    send = lambda b: calls.append(b) or reply()                                  # noqa: E731
    r = M.run(tmp_path, ["T1"], ["m"], 60, 1, send)
    assert r["sent"] == 1 and len(calls) == 1
    r = M.run(tmp_path, ["T1"], ["m"], 60, None, send)
    assert r["sent"] == 2 and r["done"] == 3 and len(calls) == 3
    ids = [json.loads(l)["id"] for l in (tmp_path / "outputs.jsonl").read_text().splitlines()]
    assert len(ids) == len(set(ids)) == 3
    rec = json.loads((tmp_path / "outputs.jsonl").read_text().splitlines()[0])
    assert rec["made_by"] == "m" and rec["model_digest"] == "sha256:abc" and rec["options"]["num_ctx"] == 100
    assert rec["served_model"] == rec["made_by"] and rec["seed"] == 0 and rec["parameters"] == rec["options"]
    assert rec["item_hash"] == M.hashlib.sha256(M.message(ITEMS, "PLAIN").encode()).hexdigest()[:16]


@pytest.mark.parametrize("bad", [reply(reason="length"), reply(prompt_tokens=90), reply(text=" ")])
def test_stops_after_recording_a_bad_reply(monkeypatch, tmp_path, bad):
    setup(monkeypatch, tmp_path)
    with pytest.raises(M.Stop):
        M.run(tmp_path, ["T1"], ["m"], 60, None, lambda b: bad)
    assert not (tmp_path / "outputs.jsonl").exists()                              # never mixed into outputs
    assert len((tmp_path / "rejected.jsonl").read_text().splitlines()) == 1       # kept apart for the report


def test_stops_on_swap_growth_and_repeated_errors(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    swaps = iter([1.0, 4.0])
    monkeypatch.setattr(M, "swap_used_gb", lambda: next(swaps))
    with pytest.raises(M.Stop, match="swap"):
        M.run(tmp_path, ["T1"], ["m"], 60, None, lambda b: reply())
    setup(monkeypatch, tmp_path)

    def boom(b):
        raise OSError("down")
    with pytest.raises(M.Stop, match="errors in a row"):
        M.run(tmp_path, ["T1"], ["m"], 60, None, boom)


def test_errors_logged_apart_and_half_written_line_ignored(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)

    def boom(b):
        raise OSError("down")
    with pytest.raises(M.Stop):
        M.run(tmp_path, ["T1"], ["m"], 60, None, boom)
    assert len((tmp_path / "errors.jsonl").read_text().splitlines()) == 3
    assert not (tmp_path / "outputs.jsonl").exists()
    out = tmp_path / "outputs.jsonl"
    out.write_text(json.dumps({"id": "a"}) + "\n" + '{"id": "b", "te')         # stopped mid-write
    assert M.done_ids(out) == {"a"}
    out.write_text('{"id": "b", "te' + "\n" + json.dumps({"id": "a"}) + "\n")  # damage elsewhere refuses
    with pytest.raises(M.Stop):
        M.done_ids(out)


def test_previous_model_released_before_the_next_loads(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    monkeypatch.setattr(M, "digests", lambda url: {"m": "a", "q": "b"})
    UNLOADED.clear()
    order = []
    M.run(tmp_path, ["T1"], ["m", "q"], 60, None, lambda b: order.append(b["model"]) or reply())
    assert order == ["m"] * 3 + ["q"] * 3 and UNLOADED == ["m"]


def test_repeat_uses_stored_options_and_never_touches_outputs(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    M.run(tmp_path, ["T1"], ["m"], 60, None, lambda b: reply(text="Same."))
    before = (tmp_path / "outputs.jsonl").read_text()
    sent = []
    res = M.repeat(tmp_path, ["T1|n1|PLAIN|m|s0"], lambda b: sent.append(b) or reply(text="Same."))
    assert res[0]["identical"] and sent[0]["options"]["num_predict"] == 20
    assert (tmp_path / "outputs.jsonl").read_text() == before
    assert len((tmp_path / "repeat-check.jsonl").read_text().splitlines()) == 1


LOOP = "Intro line here.\n" + "\n".join(f"### {k}. **Public Safety**\n- **Public Safety**: There are concerns about safety "
                                        "and crime prevention." for k in range(5))


def test_looping_cut_reply_is_a_failed_summary_and_the_run_goes_on(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    monkeypatch.setattr(M, "MAX_FAILED_SHARE", 0.5)
    replies = iter([reply(reason="length", text=LOOP), reply(), reply()])
    r = M.run(tmp_path, ["T1"], ["m"], 60, None, lambda b: next(replies))
    assert r["sent"] == 2 and r["failed"] == 1 and r["done"] == 2
    rej = [json.loads(l) for l in (tmp_path / "rejected.jsonl").read_text().splitlines()]
    assert len(rej) == 1 and rej[0]["failed"] == "loop"
    calls = []
    r = M.run(tmp_path, ["T1"], ["m"], 60, None, lambda b: calls.append(b) or reply())
    assert calls == [] and r["failed"] == 1                                       # not retried on resume


def test_failed_summaries_past_the_share_stop_the_run(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)                                                  # 3 planned: 1 failure > 5%
    with pytest.raises(M.Stop, match="failed"):
        M.run(tmp_path, ["T1"], ["m"], 60, None, lambda b: reply(reason="length", text=LOOP))


def test_looping_needs_a_long_line_three_times():
    assert M.looping(LOOP)
    assert not M.looping("Short.\nShort.\nShort.\n" + "A line of five words here.\n" * 2)
