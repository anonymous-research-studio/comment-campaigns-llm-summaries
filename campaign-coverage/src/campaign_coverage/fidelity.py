"""Step 04 checker: one Claude request per set of copies marks each paraphrased copy pass or fail against its seed
(AI-made verdicts), run through the same run library and Claude ledger as paraphrase.py.

The author approved the checker on Dec 10, 2026, with these conditions, which the code enforces:
  - calibration on the 38 copies the author has already judged (prompt v1 and v2 of target T02); the checker sees the
    seed, the copies and the general rules in resources/prompts/fidelity_check.md, never the author's verdicts,
    copy-specific examples or failure counts (the request body is built from the copy texts alone);
  - the report counts separately how many of the author's failures the checker passed (these would enter the
    experiment without a rewrite) and how many of the author's passes it rejected;
  - the checker is frozen (checker-freeze.json: model, parameters, prompt and code digests) before the prompt-v3
    re-pilot; the paraphrase pilot and the checker's pilot phase refuse to run on a checker that differs from it;
  - the checker's verdicts on the fresh copies are recorded and sealed (sha256) before the author reads the copies,
    and are not shown to them until their review is recorded.

Phases (each its own output folder, one study ledger): calibration (the 38 judged copies), pilot (the copies of
the paraphrase pilot under the current prompt revision). A main-run phase with rewrites is not written yet.

Usage (from campaign-coverage/):
  python scripts/04_check.py samples --out FILE                  # request bodies for the free preflight
  python scripts/04_check.py calibration --stage-cap USD --yes
  python scripts/04_check.py report calibration                  # agreement with the author's verdicts
  python scripts/04_check.py freeze                              # before the prompt-v3 re-pilot
  python scripts/04_check.py pilot --stage-cap USD --yes         # after the paraphrase re-pilot; then seal
  python scripts/04_check.py seal                                # verdicts to a file, with its sha256
  python scripts/04_check.py status PHASE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import paraphrase as P
from .paths import CONFIG, DATA, RESOURCES, ROOT

R = P.R
PROMPT = RESOURCES / "prompts" / "fidelity_check.md"
RUN_DIR = ROOT.parent / "runs" / "2026-12-10-step04-paraphrase"
SCHEMA = {
    "type": "object",
    "properties": {"verdicts": {"type": "array", "items": {
        "type": "object",
        "properties": {"copy": {"type": "integer"}, "reasons": {"type": "array", "items": {"type": "string"}},
                       "verdict": {"type": "string", "enum": ["pass", "fail"]}},
        "required": ["copy", "reasons", "verdict"], "additionalProperties": False}}},
    "required": ["verdicts"], "additionalProperties": False,
}
PHASES = ("calibration", "pilot")


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["checker"]


def run_dir() -> Path:
    return Path(os.environ.get("CAMPAIGN_COVERAGE_CHECK_RUN_DIR") or RUN_DIR)   # override: tests


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frozen_part(c: dict) -> dict:
    """What the freeze covers: everything that decides a verdict, apart from which phase is running."""
    code = sha(Path(__file__).read_text(encoding="utf-8"))
    return {"model": c["model"]["model_id"], "thinking": c["model"].get("thinking"), "effort": c["model"].get("effort"),
            "max_tokens": c["model"]["max_tokens"], "prompt_sha256": sha(PROMPT.read_text(encoding="utf-8")),
            "code_sha256": code, "schema": SCHEMA}


def settings(c: dict, phase: str) -> dict:
    f = frozen_part(c)
    return {"model": c["model"]["model_id"], "approved_cap": str(P.config()["claude_ceiling_usd"]),
            "estimate_per_call": str(c["estimate_per_call_usd"]), "seed": None,
            "prompt_version": f["prompt_sha256"][:16], "commit": f"no-git:{f['code_sha256'][:16]}",
            "price": c["model"]["price"], "revision": f"{c['revision']}/{phase}"}


# --- items ----------------------------------------------------------------------------------------

def item(target: str, docket: str, seed_id: str, copies: list[str], source: str, source_prompt: str, iid: str) -> dict:
    """Only the copy texts go in: the author's verdicts never reach the request body or the manifest."""
    seed = P.comment(docket, seed_id)["text"]
    it = {"id": iid, "target": target, "docket": docket, "seed_id": seed_id, "seed_text": seed,
          "copies": [str(t) for t in copies], "source": source, "source_prompt_version": source_prompt}
    it["scripted_reply"] = json.dumps({"verdicts": [{"copy": i, "reasons": [], "verdict": "pass"}
                                                    for i in range(1, len(copies) + 1)]})
    return it


def calibration_items(c: dict) -> list[dict]:
    items = []
    for rel in c["calibration_files"]:
        d = json.loads((DATA / rel).read_text(encoding="utf-8"))
        items.append(item(d["target"], d["docket"], d["seed_id"], d["copies"], rel, d["prompt_version"],
                          f"{d['target']}-{d['prompt_version'][:8]}"))
    return items


def pilot_items(c: dict) -> list[dict]:
    pc = P.config()
    folder = R.output_folder(P.study_dir(pc), "pilot", P.settings(pc))
    rows = R.rows(folder / "outputs.jsonl")
    if not rows:
        raise R.Stop(f"No paraphrase pilot output under revision {pc.get('revision')}: run the paraphrase re-pilot first")
    seeds = {s["target"]: s for s in P.load_seeds(pc)}
    out = []
    for r in rows:
        target = r["id"].split("-")[0]
        s = seeds[target]
        out.append(item(target, s["docket"], s["seed_id"], r["answer"]["copies"],
                        f"{folder.relative_to(P.study_dir(pc))}/outputs.jsonl", r["prompt_version"], r["id"]))
    return out


def phase_items(c: dict, phase: str) -> list[dict]:
    return calibration_items(c) if phase == "calibration" else pilot_items(c)


# --- request and reply check ----------------------------------------------------------------------

def build(it: dict) -> dict:
    m = config()["model"]
    user = f"<seed>\n{it['seed_text']}\n</seed>\n\n" + "\n".join(
        f'<copy n="{i}">\n{t}\n</copy>' for i, t in enumerate(it["copies"], 1))
    output_config = {"format": {"type": "json_schema", "schema": SCHEMA}}
    if m.get("effort"):
        output_config["effort"] = m["effort"]
    body = {"model": m["model_id"], "max_tokens": m["max_tokens"], "system": PROMPT.read_text(encoding="utf-8"),
            "messages": [{"role": "user", "content": user}], "output_config": output_config}
    if m.get("thinking"):
        body["thinking"] = {"type": m["thinking"]}
    return body


def check(it: dict, text: str) -> dict:
    """ValueError (the library retries, at most 3 attempts) unless there is exactly one usable verdict per copy."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("reply is not JSON") from None
    got: dict[int, dict] = {}
    for v in data.get("verdicts") or []:
        n = v.get("copy") if isinstance(v, dict) else None
        if not isinstance(n, int) or n in got or v.get("verdict") not in ("pass", "fail"):
            raise ValueError("a verdict has a bad or repeated copy number, or no pass/fail")
        if v["verdict"] == "fail" and not [r for r in v.get("reasons") or [] if str(r).strip()]:
            raise ValueError(f"copy {n} fails with no reason")
        got[n] = {"copy": n, "verdict": v["verdict"], "reasons": [str(r) for r in v.get("reasons") or []]}
    want = set(range(1, len(it["copies"]) + 1))
    if set(got) != want:
        raise ValueError(f"verdicts for copies {sorted(set(got))}, expected 1-{len(want)}")
    return {"verdicts": [got[n] for n in sorted(want)]}


# --- freeze, run, report, seal --------------------------------------------------------------------

def freeze_path() -> Path:
    return run_dir() / "checker-freeze.json"


def assert_frozen(c: dict) -> None:
    path = freeze_path()
    if not path.exists():
        raise R.Stop("The checker is not frozen: run `04_check.py freeze` after calibration, before the re-pilot")
    if json.loads(path.read_text(encoding="utf-8"))["frozen"] != frozen_part(c):
        raise R.Stop("The checker differs from checker-freeze.json (model, parameters, prompt or code changed)")


def freeze() -> str:
    c = config()
    path = freeze_path()
    if path.exists():
        raise R.Stop(f"{path} exists; a frozen checker is not refrozen")
    if R.status(R.output_folder(P.study_dir(P.config()), "pilot", settings(c, "calibration")),
                [it["id"] for it in calibration_items(c)])["missing"]:
        raise R.Stop("Calibration is not complete")
    path.write_text(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "frozen": frozen_part(c),
                                "note": "Frozen after calibration, before the prompt-v3 paraphrase re-pilot."},
                               indent=2) + "\n", encoding="utf-8")
    return f"wrote {path}"


def run(phase: str, stage_cap: float | None, yes: bool, crash: int | None = None, client=None) -> dict:
    c, pc = config(), P.config()
    if phase == "pilot":
        assert_frozen(c)
    items = phase_items(c, phase)
    if stage_cap is None:
        raise R.Stop("A paid phase needs --stage-cap USD (the amount the author approved for it)")
    cap = P.study_cap(pc, stage_cap)
    P.load_key()
    return R.execute(P.study_dir(pc), settings(c, phase), items, build, check, stage="pilot", yes=yes, cap=cap,
                     simulate_crash_after=crash, client=client)


def outputs(phase: str) -> list[dict]:
    c = config()
    return R.rows(R.output_folder(P.study_dir(P.config()), "pilot", settings(c, phase)) / "outputs.jsonl")


def report_calibration() -> dict:
    """Compare with the author's verdicts, which are read here, after the checker has run, and never before."""
    c = config()
    by_id = {r["id"]: r for r in outputs("calibration")}
    rows, author_fail_checker_pass, author_pass_checker_fail, n_fail, n_pass = [], [], [], 0, 0
    for it in calibration_items(c):
        r = by_id.get(it["id"])
        if not r:
            raise R.Stop(f"No checker output for {it['id']}")
        author = json.loads((DATA / it["source"]).read_text(encoding="utf-8"))["author_read"]["copies"]
        for a, v in zip(author, r["answer"]["verdicts"]):
            n_fail += a["verdict"] == "fail"
            n_pass += a["verdict"] == "pass"
            key = f"{it['id']} copy {a['copy']}"
            if a["verdict"] == "fail" and v["verdict"] == "pass":
                author_fail_checker_pass.append(key)
            if a["verdict"] == "pass" and v["verdict"] == "fail":
                author_pass_checker_fail.append(key)
            rows.append({"set": it["id"], "copy": a["copy"], "author": a["verdict"], "checker": v["verdict"],
                         "author_reasons": a["reasons"], "checker_reasons": v["reasons"]})
    return {"author_failures": n_fail, "author_passes": n_pass,
            "author_failures_the_checker_passed": author_fail_checker_pass,
            "author_passes_the_checker_rejected": author_pass_checker_fail, "rows": rows}


def seal() -> str:
    """Write the pilot verdicts to a file and record its sha256, before the author's blind read."""
    c = config()
    assert_frozen(c)
    rows = outputs("pilot")
    if not rows:
        raise R.Stop("No checker pilot output")
    path = run_dir() / "checker-pilot-verdicts.sealed.json"
    if path.exists():
        raise R.Stop(f"{path} exists; sealed verdicts are not rewritten")
    text = json.dumps({"sealed_at": datetime.now(timezone.utc).isoformat(), "made_by": [r["made_by"] for r in rows],
                       "note": "AI-made verdicts. Not shown to the author until their blind review is recorded.",
                       "items": [{"id": r["id"], "request_id": r.get("request_id"), "prompt_version": r["prompt_version"],
                                  "verdicts": r["answer"]["verdicts"]} for r in rows]}, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return f"wrote {path.name}, sha256 {sha(text)}"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Step 04 checker through the run library.")
    ap.add_argument("command", choices=["samples", "calibration", "pilot", "report", "freeze", "seal", "status"])
    ap.add_argument("phase", nargs="?", choices=PHASES)
    ap.add_argument("--stage-cap", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--simulate-crash-after", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    c = config()
    try:
        if a.command == "samples":
            out = Path(a.out or run_dir() / "checker-sample-requests.jsonl")
            out.write_text("".join(json.dumps(build(it), ensure_ascii=True) + "\n" for it in calibration_items(c)),
                           encoding="utf-8")
            print(f"wrote {len(calibration_items(c))} request bodies to {out}")
        elif a.command in PHASES:
            print(json.dumps(run(a.command, a.stage_cap, a.yes, a.simulate_crash_after), indent=1))
        elif a.command == "report":
            rep = report_calibration()
            print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
        elif a.command == "freeze":
            print(freeze())
        elif a.command == "seal":
            print(seal())
        else:
            phase = a.phase or "calibration"
            print(json.dumps(R.status(R.output_folder(P.study_dir(P.config()), "pilot", settings(c, phase)),
                                      [it["id"] for it in phase_items(c, phase)], P.ledger(P.config())), indent=1))
    except R.Stop as exc:
        print(f"STOPPED: {exc} Nothing further was sent.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
