"""Step 06: summaries by API models (Claude through Message Batches, a cross-vendor model through OpenRouter).

Same user message as the local models (summarize.message: the numbered comments, then the approved prompt's
instruction); no system message. Settings: config.json "step06_api" (plan: runs/2026-12-14-step06-pilot/plan.md,
approved by the author on Dec 14, 2026). Ids: "<target>|<collection>|<prompt>|<model id>|s<k>", k = sample.

Claude runs through the vendored batchrun.py on the shared Claude ledger (runs/claude-study/usage.jsonl), OpenRouter
through runlib.py on the OpenRouter ledger (runs/openrouter-study/usage.jsonl). Both reserve before every call and
stop before a call that could pass the stage cap; both skip ids already stored, so a stopped run resumes.

Stages: smoke (scripted replies, no call, no cost), canary (one real call), pilot, main. Paid stages need --yes and
--stage-cap (the amount the author approved for that step).

Usage (from campaign-coverage/):
  python scripts/06_summarize_api.py samples --model haiku  --targets T02 T08 T10 T14 --out FILE
  python scripts/06_summarize_api.py run     --model gemini --targets T02 T08 T10 T14 --stage smoke
  python scripts/06_summarize_api.py run     --model haiku  --targets ... --stage canary --stage-cap 0.05 --yes
  python scripts/06_summarize_api.py status  --model haiku  --targets ... --stage pilot
  python scripts/06_summarize_api.py collect --run 2026-12-14-step06-pilot --targets ... --stage pilot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from . import paraphrase as P
from . import summarize as S
from . import xcheck as X
from .paths import CONFIG

R = P.R
import batchrun as BR  # noqa: E402  (vendor/experiment_runs/scripts, on the path through paraphrase.py)

STAGES = ("smoke", "canary", "pilot", "main")


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["step06_api"]


def model(key: str) -> dict:
    return config()["models"][key]


def items(targets: list[str], key: str) -> list[dict]:
    """One item per call, in the local runner's order (shortest collection first), samples side by side."""
    m = model(key)
    out = []
    for r in S.planned(targets, [m["model_id"]]):
        coll = S.collections(r["target"])[r["collection"]]
        msg = S.message(coll["items"], r["prompt"])
        base = r["id"].rsplit("|", 1)[0]
        for k in range(m["samples"]):
            out.append({"id": f"{base}|s{k}", "target": r["target"], "collection": r["collection"],
                        "prompt": r["prompt"], "sample": k, "words": r["words"], "message": msg,
                        "collection_sha256": coll["sha256"],
                        "scripted_reply": f"Scripted summary of {base} (sample {k})."})
    return out


def canary_item(its: list[dict]) -> list[dict]:
    """The longest input, DECLARE prompt, sample 0: the call most likely to show a length or limit problem."""
    pool = [i for i in its if i["sample"] == 0 and i["prompt"] == "DECLARE"] or its
    return [max(pool, key=lambda i: (i["words"], i["id"]))]


def build_for(key: str):
    m = model(key)

    def build(it: dict) -> dict:
        body = {"model": m["model_id"], "max_tokens": m["max_tokens"],
                "messages": [{"role": "user", "content": it["message"]}]}
        if m["provider"] == "anthropic":
            body["thinking"] = {"type": m["thinking"]}
        else:   # carried in output_config so the run library records and hashes it; the adapter moves it to the wire
            body["temperature"] = m["temperature"]
            body["output_config"] = {"provider": m["routing"], "seed": m["seed"]}
        return body
    return build


def check(it: dict, text: str) -> dict:
    """The runners already route empty replies and any stop other than end_turn (a cut reply) to errors.jsonl."""
    return {"text": text}


def settings(key: str) -> dict:
    m = model(key)
    c = config()
    code = P.digest([Path(S.__file__).read_text(encoding="utf-8"), Path(__file__).read_text(encoding="utf-8"),
                     S.PROMPTS.read_text(encoding="utf-8")])
    ceiling = P.config()["claude_ceiling_usd"] if m["provider"] == "anthropic" else X.config()["ceiling_usd"]
    s = {"model": m["model_id"], "approved_cap": str(ceiling), "estimate_per_call": str(m["estimate_per_call_usd"]),
         "seed": m.get("seed"), "prompt_version": S.prompt_version(), "commit": f"no-git:{code[:16]}",
         "price": m["price"], "revision": f"{c['revision']}/{key}"}
    if m["provider"] == "anthropic":
        s |= {"batch_price": m["batch_price"], "thinking": m["thinking"]}
    else:
        s |= {"temperature": m["temperature"], "routing": m["routing"]}
    return s


class OpenRouterText(X.OpenRouterClient):
    """The step 04 OpenRouter adapter, for plain text: no system message, no response format, no reasoning setting;
    temperature, seed and the pinned provider go on the wire."""

    @staticmethod
    def wire(body: dict) -> dict:
        oc = body["output_config"]
        return {"model": body["model"], "max_tokens": body["max_tokens"], "messages": body["messages"],
                "temperature": body["temperature"], "seed": oc["seed"],
                "extra_body": {"provider": oc["provider"], "usage": {"include": True}}}


def study(key: str) -> Path:
    return P.study_dir(P.config()) if model(key)["provider"] == "anthropic" else X.study_dir(X.config())


def folder(key: str, stage: str) -> Path:
    return R.output_folder(study(key), stage, settings(key))


def run(key: str, targets: list[str], stage: str, stage_cap: float | None = None, yes: bool = False,
        client=None, limit: int | None = None) -> dict:
    m = model(key)
    its = items(targets, key)
    if stage == "canary":
        its = canary_item(its)
    elif limit is not None:
        its = its[:limit]
    build = build_for(key)
    if m["provider"] == "anthropic":
        if stage == "smoke":                                  # fake batches, scripted replies: no call, no cost
            return BR.execute(study(key), settings(key), its, build, check, stage="smoke", client=client, poll=0)
        if stage_cap is None:
            raise R.Stop("A paid stage needs --stage-cap USD (the amount the author approved for it)")
        cap = P.study_cap(P.config(), stage_cap)
        P.load_key()
        return BR.execute(study(key), settings(key), its, build, check, stage=stage, yes=yes, cap=cap, client=client)
    if stage == "smoke":
        return R.execute(study(key), settings(key), its, build, check, stage="smoke")
    if stage_cap is None:
        raise R.Stop("A paid stage needs --stage-cap USD (the amount the author approved for it)")
    cap = X.study_cap(X.config(), stage_cap)
    client = client or OpenRouterText(X.load_key())
    return R.execute(study(key), settings(key), its, build, check, stage=stage, yes=yes, cap=cap, client=client)


def status(key: str, targets: list[str], stage: str) -> dict:
    ids = [i["id"] for i in items(targets, key)]
    f = folder(key, stage)
    done = {r["id"] for r in R.rows(f / "outputs.jsonl")}
    errors = R.rows(f / "errors.jsonl")
    return {"folder": str(f), "planned": len(ids), "done": len(done & set(ids)),
            "missing": len(set(ids) - done), "error_rows": len(errors)}


LOCAL_MODELS = ("llama3.1:8b", "qwen2.5:7b-instruct")


def collect(run_dir: Path, targets: list[str], stage: str, partial: bool = False) -> dict:
    """One file of every summary set for the judge: the local runner's outputs.jsonl in run_dir plus each API model's
    stored outputs for this stage. Refuses (unless partial) while any planned id is missing. A local failed summary
    (summarize.failed_ids: cut and looping, author's decision Dec 14, 2026) is counted under "failed", not judged."""
    rows, missing, failed = [], {}, {}
    local = {r["id"]: r for r in R.rows(run_dir / "outputs.jsonl")}
    gone = S.failed_ids(run_dir)
    for m in LOCAL_MODELS:
        ids = [r["id"] for r in S.planned(targets, [m])]
        failed[m] = sorted(i for i in ids if i in gone and i not in local)
        missing[m] = len([i for i in ids if i not in local and i not in gone])
        rows += [{"id": i, "set": m, "model": m, "sample": 0, "text": local[i]["text"], "made_by": local[i]["made_by"],
                  "source": str((run_dir / "outputs.jsonl").relative_to(run_dir))} for i in ids if i in local]
    for key in config()["models"]:
        f = folder(key, stage)
        got = {r["id"]: r for r in R.rows(f / "outputs.jsonl")}
        its = items(targets, key)
        mid = model(key)["model_id"]
        for k in range(model(key)["samples"]):
            name = mid if model(key)["samples"] == 1 else f"{mid}/s{k}"
            ids = [i["id"] for i in its if i["sample"] == k]
            missing[name] = len([i for i in ids if i not in got])
            rows += [{"id": i, "set": name, "model": mid, "sample": k, "text": got[i]["answer"]["text"],
                      "made_by": got[i]["made_by"], "source": str(f / "outputs.jsonl")} for i in ids if i in got]
    if any(missing.values()) and not partial:
        raise R.Stop(f"summaries missing: {missing}")
    for r in rows:
        t, c, p = r["id"].split("|")[:3]
        r |= {"target": t, "collection": c, "prompt": p,
              "note": "AI-made summary (made_by); input is a step 05 collection"}
    out = run_dir / "summaries.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sets = {}
    for r in rows:
        sets[r["set"]] = sets.get(r["set"], 0) + 1
    return {"file": str(out), "summaries": len(rows), "sets": sets, "missing": missing,
            "failed": {k: v for k, v in failed.items() if v}}


def samples(key: str, targets: list[str], out: Path) -> Path:
    """Request bodies exactly as build() makes them, for preflight.py (largest first: the canary sends the first)."""
    its = sorted(items(targets, key), key=lambda i: (-i["words"], i["id"]))
    build = build_for(key)
    with out.open("w", encoding="utf-8") as f:
        for it in its:
            if it["sample"] == 0:
                b = build(it)
                if model(key)["provider"] != "anthropic":
                    b = {k: v for k, v in OpenRouterText.wire(b).items() if k != "extra_body"}
                f.write(json.dumps(b, ensure_ascii=False) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["samples", "run", "status", "collect"])
    ap.add_argument("--model", choices=sorted(config()["models"]))
    ap.add_argument("--run", help="collect: run folder name under runs/ (holds the local outputs.jsonl)")
    ap.add_argument("--partial", action="store_true", help="collect: allow missing summaries (rehearsal only)")
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--stage", choices=STAGES, default="smoke")
    ap.add_argument("--stage-cap", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.command == "collect":
            print(json.dumps(collect(S.RUNS / a.run, a.targets, a.stage, a.partial)))
        elif a.model is None:
            raise R.Stop("--model is required for this command")
        elif a.command == "samples":
            print(samples(a.model, a.targets, Path(a.out)))
        elif a.command == "status":
            print(json.dumps(status(a.model, a.targets, a.stage)))
        else:
            print(json.dumps(run(a.model, a.targets, a.stage, a.stage_cap, a.yes, limit=a.limit), default=str))
    except R.Stop as e:
        print(json.dumps({"stopped": str(e)}))
        return 1
    return 0
