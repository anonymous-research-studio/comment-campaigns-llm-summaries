"""Step 04 NLI check: splitting, windows and the pass rule, with a fake model (no download).

    .venv/bin/python -m pytest tests/test_nli.py -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from campaign_coverage import nli as N  # noqa: E402


def test_sentences_keep_quotes_and_abbreviations():
    t = 'I am a driver. "We all hope." Dr. Smith said so! New one?\nLast line'
    assert N.sentences(t) == ["I am a driver.", '"We all hope."', "Dr. Smith said so!", "New one?", "Last line"]


def test_windows_never_cut_a_premise():
    text = " ".join(f"Sentence number {i} has six words." for i in range(1, 41))     # 240 words
    assert N.windows(text, 300) == [text]
    wins = N.windows(text, 50)
    assert all(N.n_words(w) <= 50 for w in wins) and len(wins) > 1
    assert all(any(s in w for w in wins) for s in N.sentences(text))                # every sentence is in a window


class Fake:
    """Entailed unless the hypothesis contains a word the premise lacks from a short list of 'new claims'."""
    def entailment(self, pairs):
        return [0.1 if any(w in h.lower() and w not in p.lower() for w in ("because", "every", "nobody")) else 0.9 for p, h in pairs]


def test_both_directions_and_the_threshold():
    c = {"threshold": 0.5, "window_words": 250}
    seed = "Alcohol is legal. Many drivers drink. Nobody listens."
    ok = N.score(Fake(), seed, "Many drivers drink. Alcohol is legal. Nobody listens.", c)
    added = N.score(Fake(), seed, "Many drivers drink because alcohol is legal. Nobody listens.", c)
    dropped = N.score(Fake(), seed, "Alcohol is legal. Many drivers drink.", c)
    assert ok["verdict"] == "pass"
    assert added["verdict"] == "fail" and added["min_forward"] < 0.5
    assert dropped["verdict"] == "fail" and dropped["min_backward"] < 0.5 and dropped["min_forward"] >= 0.5
