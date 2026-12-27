"""Step 04 NLI check. Local and free. Dropped from G2 on Dec 10, 2026 (PREREG.md section 6) after calibration showed no
agreement with the author; kept to reproduce runs/2026-12-10-step04-paraphrase/nli-calibration.md.

Entailment both ways with the seed, sentence by sentence (author's approval, Dec 10, 2026), because a seed plus a copy
can pass the 512 tokens an NLI model reads:
  - forward (nothing added): every sentence of the copy must be entailed by the seed;
  - backward (nothing dropped): every sentence of the seed must be entailed by the copy.
The premise is the whole other text when it fits in `window_words`, otherwise every run of whole sentences that fits
(the best window counts), so no premise is ever cut off. A copy passes when every sentence, both ways, has entailment
probability at least `threshold`. The rule and threshold are fixed in config.json before calibration.

Model: config.json "nli" (pinned revision, safetensors only). Scores are model-made labels, recorded with the model
id and revision.

Usage (from campaign-coverage/):
  python scripts/04_nli.py calibrate      # the 57 copies the author has judged: agreement, written to the run folder
  python scripts/04_nli.py final          # every current copy (all targets): pass rate for G2
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import fidelity as F
from .paths import CONFIG, DATA

SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9])|\n+")


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["nli"]


ABBREV = re.compile(r"(?:^|\s)(?:Dr|Mr|Mrs|Ms|St|Jr|Sr|vs|etc|e\.g|i\.e|U\.S|No)\.$", re.I)


def sentences(text: str) -> list[str]:
    out: list[str] = []
    for s in (x.strip() for x in SPLIT.split(text)):
        if not s or not re.search(r"\w", s):
            continue
        if out and ABBREV.search(out[-1]):
            out[-1] += " " + s
        else:
            out.append(s)
    return out


def n_words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def windows(text: str, max_words: int) -> list[str]:
    """The whole text if it fits; else every maximal run of whole sentences that fits (one long sentence alone)."""
    if n_words(text) <= max_words:
        return [text]
    sents, out = sentences(text), []
    for i in range(len(sents)):
        j, words = i, 0
        while j < len(sents) and (words + n_words(sents[j]) <= max_words or j == i):
            words += n_words(sents[j])
            j += 1
        out.append(" ".join(sents[i:j]))
        if j == len(sents):
            break
    return out


class Model:
    def __init__(self, c: dict | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        c = c or config()
        self.torch = torch
        self.id, self.revision = c["model"], c["revision"]
        self.tok = AutoTokenizer.from_pretrained(self.id, revision=self.revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.id, revision=self.revision,
                                                                        use_safetensors=True).eval()
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model.to(self.device)
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent = labels["entailment"]
        self.truncated = 0

    def entailment(self, pairs: list[tuple[str, str]], batch: int = 16) -> list[float]:
        out = []
        for i in range(0, len(pairs), batch):
            chunk = pairs[i:i + batch]
            enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], return_tensors="pt", padding=True,
                           truncation="only_first", max_length=512)
            full = self.tok([p for p, _ in chunk], [h for _, h in chunk])["input_ids"]
            self.truncated += sum(len(x) > 512 for x in full)
            with self.torch.no_grad():
                logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
            out += self.torch.softmax(logits.float(), dim=-1)[:, self.ent].cpu().tolist()
        return out


def score(m, seed: str, copy: str, c: dict) -> dict:
    """Per-sentence entailment both ways; the best premise window counts for each hypothesis sentence."""
    res = {}
    for name, premise, hyp in (("forward", seed, copy), ("backward", copy, seed)):
        wins, hs = windows(premise, c["window_words"]), sentences(hyp)
        probs = m.entailment([(w, h) for h in hs for w in wins])
        best = [max(probs[i * len(wins):(i + 1) * len(wins)]) for i in range(len(hs))]
        res[name] = [{"sentence": h, "entailment": round(p, 4)} for h, p in zip(hs, best)]
    worst = min(x["entailment"] for d in res.values() for x in d)
    res["min_forward"] = min(x["entailment"] for x in res["forward"])
    res["min_backward"] = min(x["entailment"] for x in res["backward"])
    res["verdict"] = "pass" if worst >= c["threshold"] else "fail"
    return res


# --- calibration on the author's judged copies ----------------------------------------------------

def judged_sets() -> list[dict]:
    out = []
    for path in sorted((DATA / "paraphrases" / "rejected").glob("T02.prompt-*.json")) + [DATA / "paraphrases" / "T02.json"]:
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("author_read"):
            out.append({"source": str(path.relative_to(DATA)), "prompt_version": d["prompt_version"], "docket": d["docket"],
                        "seed_id": d["seed_id"], "copies": d["copies"],
                        "author": {x["copy"]: x for x in d["author_read"]["copies"]}})
    return out


def calibrate(m=None) -> dict:
    c = config()
    m = m or Model(c)
    rows = []
    for s in judged_sets():
        seed = F.P.comment(s["docket"], s["seed_id"])["text"]
        for i, t in enumerate(s["copies"], 1):
            r = score(m, seed, t, c)
            rows.append({"set": s["prompt_version"][:8], "copy": i, "author": s["author"][i]["verdict"],
                         "author_reasons": s["author"][i]["reasons"], "nli": r["verdict"],
                         "min_forward": r["min_forward"], "min_backward": r["min_backward"], "detail": r})
    fails = [r for r in rows if r["author"] == "fail"]
    passes = [r for r in rows if r["author"] == "pass"]
    return {"model": c["model"], "revision": c["revision"], "threshold": c["threshold"], "window_words": c["window_words"],
            "at": datetime.now(timezone.utc).isoformat(), "copies": len(rows), "truncated_inputs": getattr(m, "truncated", 0),
            "author_failures": len(fails), "author_passes": len(passes),
            "author_failures_nli_passed": [f"{r['set']} copy {r['copy']}" for r in fails if r["nli"] == "pass"],
            "author_passes_nli_rejected": [f"{r['set']} copy {r['copy']}" for r in passes if r["nli"] == "fail"],
            "nli_pass_rate": sum(r["nli"] == "pass" for r in rows) / len(rows), "rows": rows}


def final(m=None) -> dict:
    from . import rounds as X
    c = config()
    m = m or Model(c)
    base, rows = X.base_items(), []
    for target, s in X.states().items():
        for x in s["slots"]:
            if x["text"]:
                r = score(m, base[target]["seed_text"], x["text"], c)
                rows.append({"target": target, "slot": x["slot"], "round": x["round"], "checker": x["checker"],
                             "nli": r["verdict"], "min_forward": r["min_forward"], "min_backward": r["min_backward"],
                             "detail": r})
    return {"model": c["model"], "revision": c["revision"], "threshold": c["threshold"], "copies": len(rows),
            "truncated_inputs": getattr(m, "truncated", 0), "at": datetime.now(timezone.utc).isoformat(),
            "nli_pass_rate": sum(r["nli"] == "pass" for r in rows) / max(1, len(rows)), "rows": rows}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Step 04 NLI check (local, free).")
    ap.add_argument("command", choices=["calibrate", "final"])
    a = ap.parse_args(argv)
    res = calibrate() if a.command == "calibrate" else final()
    out = F.run_dir() / f"nli-{a.command}.json"
    if out.exists():
        out = out.with_name(f"nli-{a.command}.{res['at'][:19].replace(':', '')}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    print(f"wrote {out}")
    return 0
