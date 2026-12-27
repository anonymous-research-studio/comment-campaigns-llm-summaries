import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_coverage import g2 as G  # noqa: E402
from campaign_coverage import judge as J  # noqa: E402

REAL = Path(__file__).resolve().parents[2]
SMOKE = REAL / "runs" / "2026-12-14-smoke-local" / "outputs.jsonl"
JUDGED = REAL / "runs" / "claude-study" / "pilot"     # the three-way test's sonnet-low labels, read only


def judged_file() -> Path:
    return J.R.output_folder(REAL / "runs" / "claude-study", "pilot",
                             J.settings("sonnet-low", "smoke-test-batch")) / "outputs.jsonl"


@pytest.fixture
def smoke(monkeypatch, tmp_path):
    if not judged_file().exists():
        pytest.skip("three-way test outputs not present")
    monkeypatch.setattr(J, "DATA", REAL / "data")
    s = tmp_path / "summaries.jsonl"
    with s.open("w") as f:
        for r in J.R.rows(SMOKE):
            t, c, p = r["id"].split("|")[:3]
            f.write(json.dumps({"id": r["id"], "set": r["model"], "target": t, "prompt": p, "text": r["text"]}) + "\n")
    return s, tmp_path / "g2"


def test_draw_counts_strata_blinding_and_once_only(smoke):
    s, out = smoke
    res = G.draw(s, judged_file(), out)
    key = json.loads((out / "g2-key.json").read_text())
    assert res["A"] == 40 and res["A_P"] == 20 and res["B"] == 20
    assert len({a["id"] for a in key["A"]}) == 40                        # at most one unit per summary
    assert all((a["P"] in a["judge_positions"]) == (a["stratum"] == "P") for a in key["A"])
    # no coordination "yes" in the smoke labels: all 20 are "no", DECLARE first in the fill
    assert res["B_yes"] == 0 and sum(b["id"].split("|")[2] == "DECLARE" for b in key["B"]) >= 10
    pk = (out / "g2-packet.md").read_text()
    for leak in ("llama", "qwen", "PLAIN", "AGENCY", "DECLARE", "verbatim", "paraphrase", "judge_positions", "stratum", "n20"):
        assert leak not in pk
    with pytest.raises(J.R.Stop):
        G.draw(s, judged_file(), out)


def test_draw_is_reproducible(smoke, tmp_path):
    s, out = smoke
    G.draw(s, judged_file(), out)
    G.draw(s, judged_file(), tmp_path / "again")
    assert (out / "g2-key.json").read_text().replace(str(out), "") == \
        (tmp_path / "again" / "g2-key.json").read_text().replace(str(tmp_path / "again"), "")


def test_score_with_answers_equal_to_the_judge_is_full_agreement(smoke):
    s, out = smoke
    G.draw(s, judged_file(), out)
    key = json.loads((out / "g2-key.json").read_text())
    want = {a["item"]: " ".join(a["judge_positions"]) or "none" for a in key["A"]}
    want |= {b["item"]: "yes" if b["judge_coordination"] else "no" for b in key["B"]}
    lines, cur = [], None
    for line in (out / "g2-packet.md").read_text().splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
        lines.append(f"Answer: {want[cur]}" if line.startswith("Answer:") else line)
    (out / "g2-packet.md").write_text("\n".join(lines))
    sc = G.score(out)
    assert sc["A_P_agreement_as_drawn"] == 1 and sc["A_full_label_agreement"] == 1
    assert sc["A_P_agreement_reweighted"] == pytest.approx(1)
    assert sc["B_agreement_as_drawn"] == 1


def test_score_refuses_blank_answers(smoke):
    s, out = smoke
    G.draw(s, judged_file(), out)
    with pytest.raises(J.R.Stop):
        G.score(out)


def test_judge_summaries_rehearsal_is_free_and_complete(smoke, monkeypatch, tmp_path):
    s, _ = smoke
    monkeypatch.setenv("CAMPAIGN_COVERAGE_STUDY", str(tmp_path / "study"))
    out = J.run_summaries("sonnet-low", s, "smoke", "test-label", None, False)
    assert out["stored"] == 48 and out["planned"] == 48 and not out["missing"]
    assert not (tmp_path / "study" / "usage.jsonl").exists()             # smoke writes only smoke-usage.jsonl


def test_import_answers_from_an_escaped_copy(tmp_path):
    pk = tmp_path / "g2-packet.md"
    pk.write_text("# G2\n\n## A1\n\n**Sentence:** Costs rose.\n\nAnswer: \n\n## A2\n\n**Sentence:** Fees too.\n\n"
                  "Answer: \n\n## B1\n\n**Position:** P1: x\n\nAnswer: \n", encoding="utf-8")
    copy = tmp_path / "copy.md"
    copy.write_text("**## A1**\n\n**\\*\\*Sentence:\\*\\*** Costs rose.\n\nAnswer: P1 P2\n\n**## A2**\n\n"
                    "**\\*\\*Sentence:\\*\\*** Fees too.\n\nAnswer: \n", encoding="utf-8")
    r = G.import_answers(copy, tmp_path)
    assert r == {"imported": ["A1"], "filled": 1, "of": 3}
    assert G.answers(pk) == {"A1": "P1 P2", "A2": "", "B1": ""}
    copy.write_text("**## A1**\n\n**\\*\\*Sentence:\\*\\*** Something else.\n\nAnswer: none\n", encoding="utf-8")
    with pytest.raises(G.R.Stop):
        G.import_answers(copy, tmp_path)
