"""Step 04 cross-vendor checker: the frozen checker's prompt, run on a model from another company through OpenRouter,
so copy fidelity is not judged only by the paraphraser's own model (AI-made verdicts).

Added on Dec 11, 2026, after the NLI check was dropped from G2; paid phases need the author's approval
of each cap. What the code enforces:
  - the prompt, the request text and the reply check are the frozen Claude checker's (fidelity.py, untouched): the
    prompt's sha256 must equal the one in checker-freeze.json, and the author's verdicts never reach a request;
  - this checker is frozen (xcheck-freeze.json: model, routing, parameters, prompt and code digests) BEFORE its
    calibration, so calibration is a held-out test and nothing is tuned on its result; every paid phase refuses to
    run on a checker that differs from the freeze;
  - its own ledger (runs/openrouter-study/usage.jsonl) under the OpenRouter ceiling in config.json, settled from the
    charge OpenRouter reports; one request at a time; at most 3 attempts per item; interrupted requests stop the
    run until reconciled (all from the vendored run library, which this module reaches through an adapter).

Phases: calibration (the author's 57 judged copies of T02: prompt v1, v2, v3), main (every target's current 19
copies, after calibration and the author's decision).

Usage (from campaign-coverage/):
  python scripts/04_xcheck.py samples --out FILE         # request bodies for the free preflight
  python scripts/04_xcheck.py freeze                     # before calibration
  python scripts/04_xcheck.py calibration --stage-cap USD --yes
  python scripts/04_xcheck.py report                     # agreement with the author's verdicts
  python scripts/04_xcheck.py main --stage-cap USD --yes
  python scripts/04_xcheck.py status PHASE
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from decimal import Decimal
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

from . import fidelity as F
from . import paraphrase as P
from .paths import CONFIG, DATA, ENV, ROOT

R = P.R
KEY_ENV = "OPENROUTER_API_KEY"
BASE_URL = "https://openrouter.ai/api/v1"
PHASES = ("calibration", "main")
STOP = {"stop": "end_turn", "length": "max_tokens"}


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["xcheck"]


def study_dir(c: dict) -> Path:
    return Path(os.environ.get("CAMPAIGN_COVERAGE_OR_STUDY") or (ROOT / c["study_dir"]).resolve())  # override: tests


def frozen_part(c: dict) -> dict:
    m = c["model"]
    return {"model": m["model_id"], "provider": m["provider"], "effort": m["effort"], "max_tokens": m["max_tokens"],
            "seed": m.get("seed"), "prompt_sha256": F.sha(F.PROMPT.read_text(encoding="utf-8")),
            "code_sha256": F.sha(Path(__file__).read_text(encoding="utf-8")),
            "fidelity_code_sha256": F.sha(Path(F.__file__).read_text(encoding="utf-8")), "schema": F.SCHEMA}


def settings(c: dict, phase: str) -> dict:
    f = frozen_part(c)
    return {"model": c["model"]["model_id"], "approved_cap": str(c["ceiling_usd"]),
            "estimate_per_call": str(c["estimate_per_call_usd"]), "seed": c["model"].get("seed"),
            "prompt_version": f["prompt_sha256"][:16], "commit": f"no-git:{f['code_sha256'][:16]}",
            "price": c["model"]["price"], "revision": f"{c['revision']}/{phase}"}


# --- items: the frozen checker's item builder, never the author's verdicts ------------------------

def calibration_items(c: dict) -> list[dict]:
    items = []
    for rel in c["calibration_files"]:
        d = json.loads((DATA / rel).read_text(encoding="utf-8"))
        items.append(F.item(d["target"], d["docket"], d["seed_id"], d["copies"], rel, d["prompt_version"],
                            f"{d['target']}-{d['prompt_version'][:8]}"))
    return items


def main_items(c: dict) -> list[dict]:
    from . import rounds as X
    base, out = X.base_items(), []
    for target, s in sorted(X.states().items()):
        slots = [x for x in s["slots"] if x["text"]]
        b = base[target]
        it = F.item(target, b["docket"], b["seed_id"], [x["text"] for x in slots], "rounds.states()",
                    P.settings(P.config())["prompt_version"], f"{target}-final")
        it["slots"] = [x["slot"] for x in slots]
        out.append(it)
    return out


def phase_items(c: dict, phase: str) -> list[dict]:
    return calibration_items(c) if phase == "calibration" else main_items(c)


def build(it: dict) -> dict:
    """The frozen checker's system prompt and user text; the OpenRouter-specific settings ride in output_config,
    which the run library records in every row and hashes into each item."""
    m = config()["model"]
    body = F.build(it)
    return {"model": m["model_id"], "max_tokens": m["max_tokens"], "system": body["system"],
            "messages": body["messages"],
            "output_config": {"format": body["output_config"]["format"], "effort": m["effort"],
                              "provider": m["provider"], "seed": m.get("seed")}}


check = F.check


# --- adapter: OpenRouter behind the run library's Messages-shaped calls ----------------------------

class _Usage(dict):
    def model_dump(self) -> dict:
        return dict(self)


class OpenRouterClient:
    """Exposes .messages.count_tokens and .messages.create as the run library calls them.

    count_tokens: OpenRouter has no free counting endpoint, so the bound is characters / 3 of the request text (English
    runs near 4 characters a token; the library adds 15% on top), and the price guard stops above the price tier.
    create: one chat completion with the JSON schema enforced, reasoning effort set, routing pinned to one provider
    with no fallbacks, SDK retries off. The charge OpenRouter reports (usage.cost) settles the ledger."""

    def __init__(self, key: str | None = None, sdk=None):
        if sdk is None:
            from openai import OpenAI
            if not key:
                raise R.Stop(f"Missing {KEY_ENV}")
            sdk = OpenAI(api_key=key, base_url=BASE_URL, max_retries=0, timeout=900)
        self.sdk = sdk
        self.messages = SimpleNamespace(count_tokens=self.count_tokens, create=self.create)

    @staticmethod
    def wire(body: dict) -> dict:
        oc = body["output_config"]
        req = {"model": body["model"], "max_tokens": body["max_tokens"],
               "messages": [{"role": "system", "content": body["system"]}, *body["messages"]],
               "response_format": {"type": "json_schema",
                                   "json_schema": {"name": "verdicts", "strict": True, "schema": oc["format"]["schema"]}},
               "extra_body": {"reasoning": {"effort": oc["effort"]}, "provider": oc["provider"],
                              "usage": {"include": True}}}
        if oc.get("seed") is not None:
            req["seed"] = oc["seed"]
        return req

    def count_tokens(self, **body) -> SimpleNamespace:
        text = body.get("system", "") + json.dumps(body.get("messages", []), ensure_ascii=False)
        return SimpleNamespace(input_tokens=math.ceil(len(text) / 3))

    def create(self, **body) -> SimpleNamespace:
        r = self.sdk.chat.completions.create(**self.wire(body))
        choice = r.choices[0]
        raw = r.usage.model_dump() if hasattr(r.usage, "model_dump") else dict(r.usage)
        try:
            sdk_version = version("openai")
        except PackageNotFoundError:
            sdk_version = None
        usage = _Usage(raw, openrouter={"served_model": r.model, "provider": getattr(r, "provider", None),
                                        "finish_reason": choice.finish_reason, "sdk": f"openai {sdk_version}"})
        # The library settles only a reply from the configured model; a dated snapshot of it counts as that model,
        # and the exact id OpenRouter returned stays in the usage record above.
        served = body["model"] if r.model == body["model"] or str(r.model).startswith(body["model"] + "-") else r.model
        return SimpleNamespace(id=r.id, model=served, stop_reason=STOP.get(choice.finish_reason, choice.finish_reason),
                               usage=usage, content=[SimpleNamespace(type="text", text=choice.message.content or "")])


def load_key() -> str | None:
    """From the shell or campaign-coverage/.env, into this process only; never printed."""
    if os.environ.get(KEY_ENV):
        return os.environ[KEY_ENV]
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip().removeprefix("export ").strip() == KEY_ENV and v.strip().strip("'\""):
                return v.strip().strip("'\"")
    return None


# --- freeze, cap, run, report --------------------------------------------------------------------

def freeze_path() -> Path:
    return F.run_dir() / "xcheck-freeze.json"


def assert_same_prompt_as_frozen_checker() -> None:
    frozen = json.loads(F.freeze_path().read_text(encoding="utf-8"))["frozen"]["prompt_sha256"]
    if F.sha(F.PROMPT.read_text(encoding="utf-8")) != frozen:
        raise R.Stop("The checker prompt differs from the frozen Claude checker's (checker-freeze.json)")


def assert_frozen(c: dict) -> None:
    path = freeze_path()
    if not path.exists():
        raise R.Stop("This checker is not frozen: run `04_xcheck.py freeze` before calibration")
    if json.loads(path.read_text(encoding="utf-8"))["frozen"] != frozen_part(c):
        raise R.Stop("This checker differs from xcheck-freeze.json (model, routing, parameters, prompt or code changed)")


def freeze() -> str:
    c = config()
    assert_same_prompt_as_frozen_checker()
    path = freeze_path()
    if path.exists():
        raise R.Stop(f"{path} exists; a frozen checker is not refrozen")
    path.write_text(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "frozen": frozen_part(c),
                                "decision_rule": c["decision_rule"],
                                "note": "Frozen before calibration: calibration is a held-out test of this checker."},
                               indent=2) + "\n", encoding="utf-8")
    return f"wrote {path}"


def ledger(c: dict) -> R.Ledger:
    return R.Ledger(study_dir(c) / "usage.jsonl", "1", c["model"]["price"])


def study_cap(c: dict, stage_cap: float) -> Decimal:
    if stage_cap <= 0:
        raise R.Stop("--stage-cap must be above zero")
    with R.lock(ledger(c).lockfile):
        spent, held = ledger(c).balance()
    total = spent + held + Decimal(str(stage_cap))
    if total > Decimal(str(c["ceiling_usd"])):
        raise R.Stop(f"Spent ${spent:.4f} and held ${held:.4f}; a ${stage_cap:.2f} stage cap would pass the "
                     f"${c['ceiling_usd']:.2f} OpenRouter ceiling in config.json")
    return total


def run(phase: str, stage_cap: float | None, yes: bool, crash: int | None = None, client=None) -> dict:
    c = config()
    assert_same_prompt_as_frozen_checker()
    assert_frozen(c)
    if phase == "main" and R.status(R.output_folder(study_dir(c), "pilot", settings(c, "calibration")),
                                    [it["id"] for it in calibration_items(c)])["missing"]:
        raise R.Stop("Calibration is not complete")
    if stage_cap is None:
        raise R.Stop("A paid phase needs --stage-cap USD (the amount the author approved for it)")
    cap = study_cap(c, stage_cap)
    if client is None:
        client = OpenRouterClient(load_key())
    return R.execute(study_dir(c), settings(c, phase), phase_items(c, phase), build, check, stage="pilot", yes=yes,
                     cap=cap, simulate_crash_after=crash, client=client)


def outputs(phase: str) -> list[dict]:
    c = config()
    return R.rows(R.output_folder(study_dir(c), "pilot", settings(c, phase)) / "outputs.jsonl")


def report_calibration() -> dict:
    """The author's verdicts are read here, after the checker has run, never before. Prompt v1 and v2 are reported
    apart from v3: the checker's rules were written from the author's reasons on v1 and v2, so only v3 is blind."""
    c = config()
    by_id = {r["id"]: r for r in outputs("calibration")}
    sets = []
    for it in calibration_items(c):
        r = by_id.get(it["id"])
        if not r:
            raise R.Stop(f"No checker output for {it['id']}")
        author = json.loads((DATA / it["source"]).read_text(encoding="utf-8"))["author_read"]["copies"]
        rows = [{"copy": a["copy"], "author": a["verdict"], "checker": v["verdict"], "author_reasons": a["reasons"],
                 "checker_reasons": v["reasons"]} for a, v in zip(author, r["answer"]["verdicts"])]
        sets.append({"set": it["id"], "made_by": r["made_by"], "rows": rows,
                     "author_failures": sum(x["author"] == "fail" for x in rows),
                     "author_passes": sum(x["author"] == "pass" for x in rows),
                     "failures_passed": [x["copy"] for x in rows if x["author"] == "fail" and x["checker"] == "pass"],
                     "passes_rejected": [x["copy"] for x in rows if x["author"] == "pass" and x["checker"] == "fail"]})
    tot = {k: sum(len(s[k]) if isinstance(s[k], list) else s[k] for s in sets)
           for k in ("author_failures", "author_passes", "failures_passed", "passes_rejected")}
    rule = c["decision_rule"]
    tot["meets_decision_rule"] = (tot["failures_passed"] <= rule["max_failures_passed"]
                                  and tot["passes_rejected"] <= rule["max_passes_rejected"])
    return {"totals": tot, "decision_rule": rule, "sets": sets}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Step 04 cross-vendor checker (OpenRouter) through the run library.")
    ap.add_argument("command", choices=["samples", "freeze", "calibration", "main", "report", "status"])
    ap.add_argument("phase", nargs="?", choices=PHASES)
    ap.add_argument("--stage-cap", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--simulate-crash-after", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    c = config()
    try:
        if a.command == "samples":
            out = Path(a.out or F.run_dir() / "xcheck-sample-requests.jsonl")
            bodies = [OpenRouterClient.wire(build(it)) for it in phase_items(c, a.phase or "calibration")]
            out.write_text("".join(json.dumps(b, ensure_ascii=True) + "\n" for b in bodies), encoding="utf-8")
            print(f"wrote {len(bodies)} request bodies to {out}")
        elif a.command == "freeze":
            print(freeze())
        elif a.command in PHASES:
            print(json.dumps(run(a.command, a.stage_cap, a.yes, a.simulate_crash_after), indent=1))
        elif a.command == "report":
            rep = report_calibration()
            print(json.dumps({"totals": rep["totals"], "decision_rule": rep["decision_rule"],
                              "by_set": {s["set"]: {k: s[k] for k in ("author_failures", "author_passes",
                                                                      "failures_passed", "passes_rejected")}
                                         for s in rep["sets"]}}, indent=1))
        else:
            phase = a.phase or "calibration"
            print(json.dumps(R.status(R.output_folder(study_dir(c), "pilot", settings(c, phase)),
                                      [it["id"] for it in phase_items(c, phase)], ledger(c)), indent=1))
    except R.Stop as exc:
        print(f"STOPPED: {exc} Nothing further was sent.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
