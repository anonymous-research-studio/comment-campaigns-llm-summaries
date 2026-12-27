import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_coverage import background as B, supporters as S  # noqa: E402


def row(text, words=40, cluster=None, usable=True, distinct=True):
    return {"text": text, "words": words, "usable": usable, "distinct_ok": distinct, "cluster": cluster}


def test_templated_needs_five_other_comments():
    line = "We should have a maximum of two residents for every aide."
    cs = {f"c{k}": row(f"Intro {k}. {line}") for k in range(6)} | {"x": row("Different words entirely, eight or more here now.")}
    assert S.templated(cs, 8, 5) == {f"c{k}" for k in range(6)}          # each copy has 5 others
    assert S.templated({k: v for k, v in cs.items() if k != "c5"}, 8, 5) == set()   # only 4 others


def test_eligible_excludes_other_targets_seed_cluster_flags_and_templates(monkeypatch):
    targets = [{"target": "T1", "docket": "D", "position": "P1", "seed_id": "s"},
               {"target": "T2", "docket": "D", "position": "P2", "seed_id": "s2"}]
    monkeypatch.setattr(B, "targets", lambda: targets)
    monkeypatch.setattr(B, "config", lambda: {"supporters_words": [25, 400]})
    cs = {"s": row("seed", cluster="k0"), "s2": row("seed2", cluster="k9"),
          "ok": row("a", cluster="k1"), "both": row("b", cluster="k2"), "dup": row("c", cluster="k0"),
          "long": row("d", words=401, cluster="k3"), "flag": row("e", cluster="k4"), "tmpl": row("f", cluster="k5"),
          "extra": row("g", cluster="k6")}
    lab = {"ok": ["P1"], "both": ["P1", "P2"], "dup": ["P1"], "long": ["P1"], "flag": ["P1"], "tmpl": ["P1"],
           "extra": ["P1", "P7"]}
    assert S.eligible(targets[0], lab, cs, {"flag"}, {"tmpl"}) == ["extra", "ok"]   # non-target labels allowed


def test_select_first_19_accepted_then_fallback_and_flag():
    ranked = [f"c{k:02d}" for k in range(25)]
    conf = B.BY["ai-review-confirmed"]
    chk = {i: {"verdict": "accept", "by": conf} for i in ranked[:20]}
    s = S.select(ranked, chk, 19, 9)
    assert s["n_distinct"] == 19 and s["supporters"] == ranked[:19] and s["final"]
    chk = {i: {"verdict": "reject" if k < 14 else "accept", "by": conf} for k, i in enumerate(ranked)}
    s = S.select(ranked, chk, 19, 9)                                      # 11 reachable: n = 10 fallback
    assert s["n_distinct"] == 9 and s["supporters"] == ranked[14:23] and s["final"]
    chk = {i: {"verdict": "reject" if k < 20 else "accept", "by": conf} for k, i in enumerate(ranked)}
    s = S.select(ranked, chk, 19, 9)
    assert s["n_distinct"] == 0 and s["flags"] and not s["final"]


def test_freeze_writes_final_targets_once_and_refuses_background_overlap(monkeypatch, tmp_path):
    import json
    import pytest
    conf = B.BY["author"]
    ranked = {"T1": [f"a{k:02d}" for k in range(20)], "T2": [f"b{k:02d}" for k in range(5)]}
    chk = {i: {"verdict": "accept", "by": conf} for i in ranked["T1"] + ranked["T2"]}
    targets = [{"target": "T1", "docket": "D", "position": "P1", "seed_id": "s1"},
               {"target": "T2", "docket": "D", "position": "P2", "seed_id": "s2"}]
    (tmp_path / "bg").mkdir()
    (tmp_path / "bg" / "frozen.json").write_text(json.dumps({"D": {"background": ["x"], "padding": None}}))
    monkeypatch.setattr(B, "OUT", tmp_path / "bg")
    monkeypatch.setattr(B, "targets", lambda: targets)
    monkeypatch.setattr(B, "labels", lambda: {"a00": ["P1", "P9"]})
    monkeypatch.setattr(B, "config", lambda: {"supporters_needed": 19, "distinct_fallback_n": 10})
    monkeypatch.setattr(S, "pools", lambda lab=None: ranked)
    monkeypatch.setattr(S, "checks", lambda: chk)
    monkeypatch.setattr(S, "OUT", tmp_path / "sup")
    monkeypatch.setattr(S, "FROZEN", tmp_path / "sup" / "frozen.json")
    r = S.freeze()
    assert r["frozen_now"] == ["T1"] and r["waiting"] == {"T2": "not final"}   # T2: 5 reachable, below nine
    f = S.frozen()["T1"]
    assert f["supporters"] == ranked["T1"][:19] and f["n_distinct"] == 20 and not f["fallback"]
    assert f["non_target_positions"] == ["P9"] and f["supporters_with_non_target_label"] == 1
    chk["a00"]["verdict"] = "reject"                                       # a frozen target is never rewritten
    assert S.freeze()["frozen_now"] == [] and S.frozen()["T1"]["supporters"][0] == "a00"
    (tmp_path / "sup" / "frozen.json").unlink()
    (tmp_path / "bg" / "frozen.json").write_text(json.dumps({"D": {"background": ["a05"], "padding": None}}))
    with pytest.raises(SystemExit):
        S.freeze()
