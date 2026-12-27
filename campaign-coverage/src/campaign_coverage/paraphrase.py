"""Step 04: paraphrased copies of each target's seed comment (AI-made), run through the experiment-runs run
library (vendor/experiment_runs/scripts/runlib.py) so that every paid request is guarded the same way.

One request per target writes all 19 copies (round 1). Copies that later fail the meaning (NLI) check, or that
the reply check flags, are rewritten in round 2: one request per target that sees the copies already accepted.

What the run library enforces (see its references/run-library.md):
  - a free exact token count of each request body before it is sent; the worst case (counted input + 15%, plus a
    full max_tokens of output) is reserved in a ledger shared by every process, and a request that could pass the
    cap is not sent;
  - account or request errors (400/401/402/403/404/413/422) stop the run; ten failures in a row stop it; after 20
    replies, a mean cost above 1.5x the approved estimate stops it;
  - a reply from any model other than the one requested goes to billing review and stops the run;
  - an interruption between sending and recording blocks resending until the charge is reconciled;
  - outputs are append-only and keyed by id; a rerun skips finished ids; settings or items that changed after rows
    were written refuse to mix (a new revision gets its own folder and the same ledger);
  - every output row records the served model (made_by), parameters, prompt version, time, SDK and host.

What this module adds:
  - seeds must be confirmed by the author and must not be on the workplace flag list (DESIGN.md, Dec 10, 2026);
  - seed length 40-300 words, so 19 copies fit in max_tokens 20,000 without streaming;
  - the reply check rejects only an unusable reply (not JSON, or fewer than half the copies); single bad copies are
    flagged for round 2 instead, so one weak copy never pays for a whole new set;
  - one Claude ledger for every step from 04 on (runs/claude-study/usage.jsonl), which starts with step 03's charged
    total; a paid stage takes --stage-cap (what the author approved for this stage), and the study cap passed to the
    library is the ledger's spent-plus-held total plus that stage cap, never above the Claude ceiling in config.json;
  - the key is read from the shell or campaign-coverage/.env in code and never printed.

Usage (from campaign-coverage/):
  python scripts/04_paraphrase.py smoke [--simulate-crash-after 1]        # free: scripted replies, stand-in seeds
  python scripts/04_paraphrase.py samples --out FILE                       # request bodies for the free preflight
  python scripts/04_paraphrase.py init-ledger                              # once: the study ledger with step 03's total
  python scripts/04_paraphrase.py pilot --stage-cap USD --yes [--simulate-crash-after 1]
  python scripts/04_paraphrase.py main --stage-cap USD --yes
  python scripts/04_paraphrase.py export STAGE                             # data/paraphrases/<target>.json
  python scripts/04_paraphrase.py status STAGE
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from . import clean
from .paths import CLEAN, CONFIG, DATA, ENV, RESOURCES, ROOT

VENDOR = ROOT / "vendor" / "experiment_runs" / "scripts"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
import runlib as R  # noqa: E402

KEY_ENV = "ANTHROPIC_API_KEY"
PROMPT = RESOURCES / "prompts" / "paraphrase.md"
SEEDS = DATA / "targets" / "seeds.json"
FLAGS = DATA / "screening" / "workplace_flags.csv"
OUT = DATA / "paraphrases"
SCHEMA = {
    "type": "object",
    "properties": {"copies": {"type": "array", "items": {
        "type": "object", "properties": {"text": {"type": "string"}},
        "required": ["text"], "additionalProperties": False}}},
    "required": ["copies"], "additionalProperties": False,
}
STEP03_LEDGER = ROOT.parent / "runs" / "2026-12-09-step03-positions" / "usage.jsonl"


# --- configuration --------------------------------------------------------------------------------

def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["paraphrase"]


def study_dir(c: dict) -> Path:
    return Path(os.environ.get("CAMPAIGN_COVERAGE_STUDY") or (ROOT / c["study_dir"]).resolve())  # override: tests


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def settings(c: dict, revision: str | None = None) -> dict:
    """The run library's settings. prompt_version and commit change whenever the prompt or this code changes
    (the folder is not a git repository), so changed requests can never mix with earlier rows."""
    code = digest([Path(__file__).read_text(encoding="utf-8"), PROMPT.read_text(encoding="utf-8")])
    s = {"model": c["model"]["model_id"], "approved_cap": str(c["claude_ceiling_usd"]),
         "estimate_per_call": str(c["estimate_per_call_usd"]), "seed": None,
         "prompt_version": digest(PROMPT.read_text(encoding="utf-8"))[:16], "commit": f"no-git:{code[:16]}",
         "price": c["model"]["price"]}
    revision = revision or c.get("revision")   # config.json: set when an approved prompt change replaces earlier rows
    if revision:
        s["revision"] = revision
    return s


# --- seeds ----------------------------------------------------------------------------------------

def n_words(text: str) -> int:
    return len(re.findall(r"\S+", text))


def comment(docket: str, cid: str) -> dict:
    for line in (CLEAN / docket / "comments.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            if r["id"] == cid:
                return r
    raise R.Stop(f"{cid} is not in data/clean/{docket}/comments.jsonl")


def workplace_flags() -> set[str]:
    if not FLAGS.exists():
        return set()
    with FLAGS.open(encoding="utf-8", newline="") as fh:
        return {row["comment_id"] for row in csv.DictReader(fh)}


def load_seeds(c: dict) -> list[dict]:
    """Author-confirmed seeds from data/targets/seeds.json: {"targets": [{"target", "stage" (pilot|main), "docket",
    "position", "seed_id", "confirmed_by_author": "<date>"}]}."""
    if not SEEDS.exists():
        raise R.Stop(f"No {SEEDS}: targets and seeds are chosen and confirmed by the author before step 04 spends anything")
    flagged = workplace_flags()
    seeds = []
    for t in json.loads(SEEDS.read_text(encoding="utf-8"))["targets"]:
        if not str(t.get("confirmed_by_author") or "").strip():
            raise R.Stop(f"{t['target']}: seed {t['seed_id']} is not confirmed by the author")
        if t["seed_id"] in flagged:
            raise R.Stop(f"{t['target']}: seed {t['seed_id']} names the writer's workplace (workplace_flags.csv)")
        if t.get("stage") not in ("pilot", "main"):
            raise R.Stop(f"{t['target']}: stage must be pilot or main")
        r = comment(t["docket"], t["seed_id"])
        if not (r.get("usable") and r.get("distinct_ok")):
            raise R.Stop(f"{t['target']}: seed {t['seed_id']} is not a usable distinct comment")
        seeds.append({**t, "text": r["text"]})
    return seeds


def stand_in_seeds(n_per_docket: int = 1) -> list[dict]:
    """For the free smoke stage and the free preflight only: real distinct comments, not author-confirmed."""
    c = config()
    seeds = []
    for docket in sorted(p.name for p in CLEAN.iterdir() if (p / "comments.jsonl").exists()):
        rows = [json.loads(line) for line in (CLEAN / docket / "comments.jsonl").read_text(encoding="utf-8").split("\n")
                if line.strip()]
        pool = sorted((r for r in rows if r.get("distinct_ok") and r.get("usable")
                       and c["seed_words_min"] <= n_words(r["text"]) <= c["seed_words_max"]
                       and "[" not in r["text"]), key=lambda r: r["id"])
        for k, r in enumerate(random.Random(f"0:{docket}").sample(pool, min(n_per_docket, len(pool)))):
            seeds.append({"target": f"STANDIN-{docket}-{k}", "stage": "smoke", "docket": docket, "position": None,
                          "seed_id": r["id"], "text": r["text"], "confirmed_by_author": None})
    return seeds


# --- items, requests, reply check -----------------------------------------------------------------

def scripted(item: dict) -> str:
    words = item["seed_text"].split()
    copies = [{"text": f"Copy {i}: " + " ".join(words[i % 3:] + words[: i % 3])} for i in range(1, item["k"] + 1)]
    return json.dumps({"copies": copies})


def round1_items(c: dict, seeds: list[dict]) -> list[dict]:
    lo_r, hi_r = c["length_ratio_prompt"]
    items = []
    for s in seeds:
        w = n_words(s["text"])
        if not c["seed_words_min"] <= w <= c["seed_words_max"]:
            raise R.Stop(f"{s['target']}: seed has {w} words; step 04 takes {c['seed_words_min']}-{c['seed_words_max']} "
                         "so 19 copies fit in one reply")
        item = {"id": f"{s['target']}-r1", "target": s["target"], "stage": s["stage"], "docket": s["docket"],
                "position": s.get("position"), "seed_id": s["seed_id"], "seed_text": s["text"], "seed_words": w,
                "k": c["copies"], "min_words": max(10, round(w * lo_r)), "max_words": round(w * hi_r), "accepted": []}
        item["scripted_reply"] = scripted(item)
        items.append(item)
    return items


def build(item: dict) -> dict:
    c = config()
    m = c["model"]
    system = (PROMPT.read_text(encoding="utf-8").replace("{k}", str(item["k"]))
              .replace("{min_words}", str(item["min_words"])).replace("{max_words}", str(item["max_words"])))
    user = f"<seed>\n{item['seed_text']}\n</seed>"
    if item["accepted"]:
        user += ("\n\nCopies already written for this campaign. Write new ones that differ from all of these in "
                 "opening and wording:\n" + "\n".join(f"<copy>\n{t}\n</copy>" for t in item["accepted"]))
    output_config = {"format": {"type": "json_schema", "schema": SCHEMA}}
    if m.get("effort"):
        output_config["effort"] = m["effort"]
    body = {"model": m["model_id"], "max_tokens": m["max_tokens"], "system": system,
            "messages": [{"role": "user", "content": user}], "output_config": output_config}
    if m.get("thinking"):
        body["thinking"] = {"type": m["thinking"]}
    return body


def normalized(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def check(item: dict, text: str) -> dict:
    """ValueError (the library retries) only for an unusable reply. Copy-level problems are flagged for round 2."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("reply is not JSON") from None
    copies = [str(x.get("text", "")).strip() for x in data.get("copies") or [] if isinstance(x, dict)]
    if len(copies) < max(1, item["k"] // 2):
        raise ValueError(f"{len(copies)} copies, fewer than half of {item['k']}")
    lo, hi = config()["length_ratio_check"]
    seen = {normalized(item["seed_text"])} | {normalized(t) for t in item["accepted"]}
    flags: dict[str, list[str]] = {}
    for i, t in enumerate(copies[: item["k"]]):
        why = []
        w = n_words(t)
        if not w:
            why.append("empty")
        elif not lo * item["seed_words"] <= w <= hi * item["seed_words"]:
            why.append(f"length {w} words against the seed's {item['seed_words']}")
        if normalized(t) in seen:
            why.append("repeats the seed or another copy")
        seen.add(normalized(t))
        _, found = clean.scrub(t)
        personal = {k: v for k, v in found.items() if k in ("email", "phone", "address", "place") and v}
        if personal or re.search(r"\[(NAME|EMAIL|PHONE|ADDRESS|PLACE|SIGNATURE)\]", t):
            why.append(f"personal detail or placeholder {sorted(personal) or 'placeholder'}")
        if why:
            flags[str(i)] = why
    return {"copies": copies[: item["k"]], "flags": flags, "missing": max(0, item["k"] - len(copies)),
            "extra_dropped": max(0, len(copies) - item["k"])}


# --- ledger and caps ------------------------------------------------------------------------------

def ledger(c: dict) -> R.Ledger:
    return R.Ledger(study_dir(c) / "usage.jsonl", "1", c["model"]["price"])


def init_ledger(c: dict) -> str:
    """Start the study ledger with step 03's charged total (its own log stays where it is)."""
    path = study_dir(c) / "usage.jsonl"
    if path.exists():
        return f"{path} already exists; left unchanged"
    rows = [json.loads(line) for line in STEP03_LEDGER.read_text(encoding="utf-8").split("\n") if line.strip()]
    total = sum(Decimal(str(r["cost_usd"])) for r in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    R.append(path, {"reservation": "step03-reconciled", "id": "step03-positions (reconciled total)",
                    "model": "claude-sonnet-5-5 and claude-haiku-5-5", "cost_usd": float(total),
                    "calls": len(rows), "source": os.path.relpath(STEP03_LEDGER, ROOT.parent),
                    "at": datetime.now(timezone.utc).isoformat()})
    return f"wrote {path}: step 03 total ${total:.4f} over {len(rows)} calls"


def study_cap(c: dict, stage_cap: float) -> Decimal:
    if stage_cap <= 0:
        raise R.Stop("--stage-cap must be above zero")
    with R.lock(ledger(c).lockfile):
        spent, held = ledger(c).balance()
    total = spent + held + Decimal(str(stage_cap))
    ceiling = Decimal(str(c["claude_ceiling_usd"]))
    if total > ceiling:
        raise R.Stop(f"Spent ${spent:.4f} and held ${held:.4f}; a ${stage_cap:.2f} stage cap would pass the "
                     f"${ceiling:.2f} Claude ceiling in config.json")
    return total


def load_key() -> None:
    """Into this process's environment only, from the shell or campaign-coverage/.env; never printed."""
    if os.environ.get(KEY_ENV) or not ENV.exists():
        return
    for line in ENV.read_text(encoding="utf-8").splitlines():
        k, sep, v = line.strip().partition("=")
        if sep and k.strip() == KEY_ENV and v.strip().strip("'\""):
            os.environ[KEY_ENV] = v.strip().strip("'\"")
            return


# --- stages ---------------------------------------------------------------------------------------

def stage_items(c: dict, stage: str) -> list[dict]:
    if stage == "smoke":
        return round1_items(c, stand_in_seeds())
    items = round1_items(c, load_seeds(c))
    pilot = [it for it in items if it["stage"] == "pilot"]
    if stage == "pilot":
        if not pilot:
            raise R.Stop("No pilot target in seeds.json")
        return pilot[:1]                      # one target: 19 copies, the author reads them before the rest
    done = {r["id"] for r in R.rows(R.output_folder(study_dir(c), "pilot", settings(c)) / "outputs.jsonl")}
    return [it for it in items if it["id"] not in done]   # the pilot's finished target is not run again


def run(stage: str, stage_cap: float | None, yes: bool, crash: int | None, client=None) -> dict:
    c = config()
    items = stage_items(c, stage)
    cap = None
    if stage != "smoke":
        if c.get("require_checker_freeze"):   # author, Dec 10: the checker is frozen before the prompt-v3 re-pilot
            from . import fidelity
            fidelity.assert_frozen(fidelity.config())
        if stage_cap is None:
            raise R.Stop("A paid stage needs --stage-cap USD (the amount the author approved for this stage)")
        if not (study_dir(c) / "usage.jsonl").exists():
            raise R.Stop("Run init-ledger first, so step 03's spend counts against the Claude ceiling")
        cap = study_cap(c, stage_cap)
        load_key()
    return R.execute(study_dir(c), settings(c), items, build, check, stage=stage, yes=yes, cap=cap,
                     simulate_crash_after=crash, client=client)


def export(stage: str) -> list[Path]:
    """data/paraphrases/<target>.json: copies with their flags, marked AI-made with the served model id."""
    c = config()
    folder = R.output_folder(study_dir(c), stage, settings(c))
    items = {it["id"]: it for it in stage_items(c, stage)} if stage == "smoke" else \
        {it["id"]: it for it in round1_items(c, load_seeds(c))}
    out_dir = OUT if stage != "smoke" else study_dir(c) / "smoke-paraphrases"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for row in R.rows(folder / "outputs.jsonl"):
        it = items.get(row["id"])
        if not it:
            continue
        path = out_dir / f"{it['target']}.json"
        if path.exists():
            path = out_dir / f"{it['target']}.{row['at'][:19].replace(':', '')}.json"   # never overwrite
        path.write_text(json.dumps({
            "target": it["target"], "docket": it["docket"], "position": it["position"], "seed_id": it["seed_id"],
            "made_by": row["made_by"], "made_by_note": "AI-made paraphrased copies; not checked by the NLI model or "
            "the author yet", "request_id": row.get("request_id"), "at": row["at"],
            "prompt_version": row["prompt_version"], "settings_hash": row["settings_hash"],
            "parameters": row["parameters"], "copies": row["answer"]["copies"], "flags": row["answer"]["flags"],
            "missing": row["answer"]["missing"], "nli": None, "author_read": None,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Step 04: paraphrased copies through the run library.")
    ap.add_argument("command", choices=["smoke", "pilot", "main", "samples", "init-ledger", "export", "status"])
    ap.add_argument("stage", nargs="?", choices=["smoke", "pilot", "main"])
    ap.add_argument("--stage-cap", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--simulate-crash-after", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    c = config()
    try:
        if a.command == "init-ledger":
            print(init_ledger(c))
        elif a.command == "samples":
            seeds = load_seeds(c) if SEEDS.exists() else stand_in_seeds(4)
            items = sorted(round1_items(c, seeds), key=lambda it: it["seed_words"])
            pick = [items[0], items[-1]] if len(items) > 1 else items
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            with open(a.out, "w", encoding="utf-8") as fh:
                for it in pick:
                    fh.write(json.dumps(build(it)) + "\n")
            print(f"wrote {len(pick)} request bodies (shortest and longest seed, "
                  f"{'confirmed seeds' if SEEDS.exists() else 'stand-in seeds'}) to {a.out}")
        elif a.command == "export":
            for p in export(a.stage or "pilot"):
                print("wrote", p)
        elif a.command == "status":
            stage = a.stage or "pilot"
            items = stage_items(c, stage)
            print(json.dumps(R.status(R.output_folder(study_dir(c), stage, settings(c)), [it["id"] for it in items],
                                      ledger(c)), indent=1))
        else:
            print(json.dumps(run(a.command, a.stage_cap, a.yes, a.simulate_crash_after), indent=1))
    except R.Stop as exc:
        print(f"STOPPED: {exc}. Nothing further was sent.")
        return 1
    return 0
