"""Step 06: summaries of the frozen collections by local models (Ollama). Free: no paid calls.

Prompts: resources/prompts/summarize.json (approved by the author, Dec 14, 2026). Settings: config.json "step06".
One user message per call: the numbered comment texts, then the prompt's instruction. Comment ids, sources and
docket ids are never shown. No system message is sent, so each model's default applies.

Each output record is one JSON line in the run folder's outputs file, keyed by
id = "<target>|<collection>|<prompt>|<model>|s0". Ids already present are skipped, so a stopped run restarts where it
left off. Failed summaries (author's decision, Dec 14, 2026): a reply cut at num_predict that repeats itself
(looping(): a line of 5+ words, list marks and numbering removed, occurring 3+ times) is kept in rejected.jsonl as
failed, is not retried or judged, and the run goes on; the run stops once a model's failures pass 5% of its planned
calls. The runner stops (before the next call) on: any other reply that does not end with done_reason "stop"; an input
whose prompt_eval_count leaves less than num_predict tokens of the context; swap growth above the configured limit;
free disk below the limit; N errors in a row; or the wall-time limit.

Usage (from campaign-coverage/):
  python scripts/06_summarize.py plan    --run R --targets T06 --models llama3.1:8b qwen2.5:7b-instruct
  python scripts/06_summarize.py samples --run R --targets T06 --models llama3.1:8b   # request bodies for preflight
  python scripts/06_summarize.py run     --run R --targets T06 --models ... [--max-minutes 60] [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import background as B

PROMPTS = B.ROOT / "resources" / "prompts" / "summarize.json"
COLL = B.DATA / "collections"
RUNS = B.ROOT.parent / "runs"


class Stop(Exception):
    pass


def settings() -> dict:
    return json.loads(B.CONFIG.read_text(encoding="utf-8"))["step06"]


def prompts() -> dict:
    return json.loads(PROMPTS.read_text(encoding="utf-8"))


def prompt_version() -> str:
    p = prompts()
    core = {k: p[k] for k in ("header", "comment", "instructions")}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def collections(target: str) -> dict:
    c = json.loads((COLL / f"{target}.json").read_text(encoding="utf-8"))["collections"]
    add = COLL / "addenda" / f"{target}.json"
    if add.exists():
        c |= json.loads(add.read_text(encoding="utf-8"))["collections"]
    return c


def message(items: list[dict], prompt: str) -> str:
    p = prompts()
    parts = [p["header"].format(n=len(items))]
    parts += [p["comment"].format(k=k, text=x["text"]) for k, x in enumerate(items, 1)]
    parts.append(p["instructions"][prompt])
    return "\n\n".join(parts)


def body(model: str, items: list[dict], prompt: str) -> dict:
    s = settings()
    return {"model": model, "messages": [{"role": "user", "content": message(items, prompt)}], "stream": False,
            "options": {"temperature": s["temperature"], "seed": s["seed"], "num_ctx": s["num_ctx"],
                        "num_predict": s["num_predict"]}}


def planned(targets: list[str], models: list[str], prompts_: list[str] | None = None) -> list[dict]:
    """Planned calls in run order: model by model, then collections from shortest to longest, then prompts."""
    ps = prompts_ or list(prompts()["instructions"])
    out = []
    for m in models:
        rows = []
        for t in targets:
            for name, c in collections(t).items():
                rows += [{"id": f"{t}|{name}|{p}|{m}|s0", "target": t, "collection": name, "prompt": p, "model": m,
                          "words": c["words"]} for p in ps]
        out += sorted(rows, key=lambda r: (r["words"], r["target"], r["collection"], ps.index(r["prompt"])))
    return out


def done_ids(path: Path) -> set[str]:
    """Ids already stored. A half-written last line (a stop mid-write) is ignored; a bad line elsewhere refuses."""
    if not path.exists():
        return set()
    lines = [l for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]
    out = set()
    for k, l in enumerate(lines):
        try:
            out.add(json.loads(l)["id"])
        except (json.JSONDecodeError, KeyError):
            if k == len(lines) - 1 and not path.read_text(encoding="utf-8").endswith("\n"):
                continue
            raise Stop(f"{path}: line {k + 1} is not a complete record")
    return out


def host() -> dict:
    """Run host for the record (checklist item 23)."""
    import platform
    import sys

    def sh(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=B.ROOT, timeout=30).stdout.strip()
        except Exception:
            return None
    return {"machine": sh("sysctl", "-n", "machdep.cpu.brand_string"), "memory_bytes": sh("sysctl", "-n", "hw.memsize"),
            "os": platform.platform(), "python": sys.version.split()[0], "ollama": sh("ollama", "--version"),
            "commit": sh("git", "rev-parse", "--short", "HEAD"),
            "uncommitted_files": len((sh("git", "status", "--porcelain", ".") or "").splitlines()),
            "at": datetime.now(timezone.utc).isoformat()}


def http(method: str, url: str, data: dict | None = None, timeout: int = 900) -> dict:
    req = urllib.request.Request(url, method=method, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def digests(url: str) -> dict[str, str]:
    return {m["name"]: m["digest"] for m in http("GET", f"{url}/api/tags")["models"]}


def unload(url: str, model: str) -> None:
    """Release a model from memory before the next one loads (keep_alive 0), so two models never sit in memory."""
    http("POST", f"{url}/api/generate", {"model": model, "keep_alive": 0}, 120)


def swap_used_gb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) / 1024 if m else 0.0


def free_disk_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1024 ** 3


def std_fields(rec: dict, msg: str) -> dict:
    """Field names the experiment-runs gate reads, derived from the record and the exact message sent."""
    return {"served_model": rec["model"], "parameters": rec["options"], "seed": rec["options"]["seed"],
            "at": rec["finished_at"],
            "settings_hash": hashlib.sha256(json.dumps(rec["options"], sort_keys=True).encode()).hexdigest()[:16],
            "item_hash": hashlib.sha256(msg.encode("utf-8")).hexdigest()[:16]}


MAX_FAILED_SHARE = 0.05


def looping(text: str | None) -> bool:
    """True when some line of at least 5 words (list marks, numbering, bold and heading marks removed) occurs 3+ times."""
    seen: dict[str, int] = {}
    for line in (text or "").split("\n"):
        k = re.sub(r"^[\s#>*\-\d.)]+", "", line).replace("**", "").strip().lower()
        if len(k.split()) >= 5:
            seen[k] = seen.get(k, 0) + 1
            if seen[k] >= 3:
                return True
    return False


def is_failed(rec: dict) -> bool:
    """A rejected record that counts as a failed summary: cut at num_predict and looping."""
    return rec.get("done_reason") == "length" and looping(rec.get("text"))


def failed_ids(run_dir: Path) -> set[str]:
    f = run_dir / "rejected.jsonl"
    if not f.exists():
        return set()
    return {r["id"] for r in map(json.loads, filter(str.strip, f.read_text(encoding="utf-8").split("\n")))
            if is_failed(r)}


def check_reply(r: dict, num_ctx: int, num_predict: int) -> None:
    if r.get("done_reason") != "stop":
        raise Stop(f"done_reason {r.get('done_reason')!r}: the reply did not end normally")
    if r.get("prompt_eval_count", 0) > num_ctx - num_predict:
        raise Stop(f"prompt_eval_count {r.get('prompt_eval_count')} leaves less than {num_predict} tokens of "
                   f"num_ctx {num_ctx}: the input may have been cut")
    if not (r.get("message", {}).get("content") or "").strip():
        raise Stop("empty reply")


def run(run_dir: Path, targets: list[str], models: list[str], max_minutes: float, limit: int | None,
        send=None) -> dict:
    s = settings()
    url = s["ollama_url"]
    send = send or (lambda b: http("POST", f"{url}/api/chat", b))
    out = run_dir / "outputs.jsonl"
    plan = planned(targets, models)
    (run_dir / "planned_ids.txt").write_text("".join(r["id"] + "\n" for r in plan), encoding="utf-8")
    have = done_ids(out)
    failed = failed_ids(run_dir)
    per_model = {m: sum(1 for r in plan if r["model"] == m) for m in models}
    dig = digests(url)
    missing = [m for m in models if m not in dig]
    if missing:
        raise Stop(f"models not in Ollama: {missing}")
    with (run_dir / "run-host.jsonl").open("a", encoding="utf-8") as f:     # one line per start or restart
        f.write(json.dumps(host() | {"models": {m: dig[m] for m in models}}) + "\n")
    swap0, t0 = swap_used_gb(), time.time()
    version = prompt_version()
    sent = errors = 0
    current = None
    for row in plan:
        if row["id"] in have or row["id"] in failed:
            continue
        if limit is not None and sent >= limit:
            break
        if current is not None and row["model"] != current:
            unload(url, current)
        current = row["model"]
        if (time.time() - t0) / 60 > max_minutes:
            raise Stop(f"wall time over {max_minutes} min")
        if swap_used_gb() - swap0 > s["stop"]["max_swap_growth_gb"]:
            raise Stop(f"swap grew by more than {s['stop']['max_swap_growth_gb']} GB")
        if free_disk_gb(run_dir) < s["stop"]["min_free_disk_gb"]:
            raise Stop("free disk below the limit")
        coll = collections(row["target"])[row["collection"]]
        b = body(row["model"], coll["items"], row["prompt"])
        started = datetime.now(timezone.utc).isoformat()
        try:
            r = send(b)
        except Exception as e:                       # network or server error: logged apart, retried on restart
            errors += 1
            with (run_dir / "errors.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": row["id"], "at": started, "error": repr(e)[:500]}) + "\n")
            if errors >= s["stop"]["max_consecutive_errors"]:
                raise Stop(f"{errors} errors in a row; last: {e}")
            continue
        errors = 0
        rec = {"id": row["id"], "target": row["target"], "collection": row["collection"], "prompt": row["prompt"],
               "model": r.get("model"), "model_digest": dig[row["model"]], "made_by": r.get("model"),
               "options": b["options"], "prompt_version": version, "collection_sha256": coll["sha256"],
               "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
               "prompt_eval_count": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
               "total_duration_s": (r.get("total_duration") or 0) / 1e9,
               "load_duration_s": (r.get("load_duration") or 0) / 1e9,
               "prompt_eval_duration_s": (r.get("prompt_eval_duration") or 0) / 1e9,
               "eval_duration_s": (r.get("eval_duration") or 0) / 1e9,
               "done_reason": r.get("done_reason"), "text": (r.get("message") or {}).get("content"),
               "note": "AI-made summary (made_by); input is a step 05 collection"}
        rec |= std_fields(rec, b["messages"][0]["content"])
        try:
            check_reply(r, b["options"]["num_ctx"], b["options"]["num_predict"])
        except Stop as e:                               # kept apart (rejected.jsonl), never mixed into outputs
            bad = is_failed(rec)
            with (run_dir / "rejected.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec | {"rejected_because": str(e), "failed": "loop" if bad else None},
                                   ensure_ascii=False) + "\n")
            if not bad:
                raise
            failed.add(row["id"])
            n = sum(1 for i in failed if i.split("|")[3] == row["model"])
            if n > MAX_FAILED_SHARE * per_model[row["model"]]:
                raise Stop(f"{row['model']}: {n} failed (looping) summaries, above {MAX_FAILED_SHARE:.0%} of "
                           f"{per_model[row['model']]}")
            continue
        with out.open("a", encoding="utf-8") as f:                   # append-only, one record per id
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sent += 1
    return {"sent": sent, "done": len(done_ids(out)), "failed": len(failed), "planned": len(plan),
            "swap_growth_gb": round(swap_used_gb() - swap0, 2), "minutes": round((time.time() - t0) / 60, 1)}


def repeat(run_dir: Path, ids: list[str], send=None) -> list[dict]:
    """Re-send stored calls with the options they were sent with and compare the text (checklist item 21: do
    temperature 0 and seed 0 take effect?). Results go to repeat-check.jsonl, never to outputs.jsonl."""
    url = settings()["ollama_url"]
    send = send or (lambda b: http("POST", f"{url}/api/chat", b))
    stored = {r["id"]: r for r in map(json.loads, (run_dir / "outputs.jsonl").read_text(encoding="utf-8").splitlines())}
    results = []
    for i in ids:
        r0 = stored[i]
        model = i.split("|")[3]
        items = collections(r0["target"])[r0["collection"]]["items"]
        b = body(model, items, r0["prompt"]) | {"options": r0["options"]}
        r = send(b)
        text = (r.get("message") or {}).get("content")
        res = {"id": i, "at": datetime.now(timezone.utc).isoformat(), "options": r0["options"],
               "identical": text == r0["text"], "stored_words": len(r0["text"].split()),
               "repeat_words": len((text or "").split()), "done_reason": r.get("done_reason"), "text": text}
        with (run_dir / "repeat-check.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        results.append({k: v for k, v in res.items() if k != "text"})
    return results


def samples(run_dir: Path, targets: list[str], models: list[str]) -> Path:
    """Request bodies built by this code, largest first (the preflight canary sends the first)."""
    rows = sorted(planned(targets, models[:1]), key=lambda r: -r["words"])
    path = run_dir / "sample-requests.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(body(r["model"], collections(r["target"])[r["collection"]]["items"], r["prompt"]),
                               ensure_ascii=False) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "samples", "run", "repeat"])
    ap.add_argument("--run", required=True, help="run folder name under runs/")
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", nargs="+", help="repeat: stored ids to send again")
    a = ap.parse_args(argv)
    run_dir = RUNS / a.run
    if not run_dir.is_dir():
        raise SystemExit(f"{run_dir} does not exist")
    if a.command == "plan":
        rows = planned(a.targets, a.models)
        print(json.dumps({"calls": len(rows), "words": sum(r["words"] for r in rows), "prompt_version": prompt_version()}))
    elif a.command == "repeat":
        print(json.dumps(repeat(run_dir, a.ids)))
    elif a.command == "samples":
        print(samples(run_dir, a.targets, a.models))
    else:
        try:
            print(json.dumps(run(run_dir, a.targets, a.models, a.max_minutes, a.limit)))
        except Stop as e:
            print(json.dumps({"stopped": str(e), "done": len(done_ids(run_dir / "outputs.jsonl"))}))
            return 1
    return 0
