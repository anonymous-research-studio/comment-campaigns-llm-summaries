"""Step 03: a position list per docket (AI-drafted, author-checked) and position labels per comment
(AI-assisted; the author confirms every comment later used as DISTINCT support).

Parts:
  draft   one request per docket: a seeded sample of distinct comments plus one copy of every campaign
          letter; the model returns 8-14 positions. The list is written to data/positions/<docket>/draft.json,
          marked AI-made. The author checks it and saves data/positions/<docket>/positions.json with
          "checked_by_author": "<date>".
  assign  every distinct comment plus every campaign representative, 20 per request, labeled against the
          author-checked list. --use-draft-lists (pilot only) labels against the unchecked draft instead;
          those rows go to their own file and are never used as data.

Stages: smoke (scripted model, free, writes under results/positions-smoke/) -> pilot -> main.

Spending (guard.py):
  --dry-run prints the plan and estimate and sends nothing. A paid run needs --max-cost, at most the
  approved cap in resources/config.json, and --yes, given only after the author approved the run and cap.
  Before each request its worst case (input at 3 characters per token, doubled, plus a full max_tokens of
  output) is reserved against the cap, counting everything already in the usage log (one log for all of
  step 03: canary, pilot, retries, main), so parallel requests cannot pass the cap together.
  Stops: account or request errors (401/403/402/404/400) at once; ten failures in a row; a reply from a
  model other than the one requested; once 20 replies are in, a mean cost above 1.5 times the estimate.
  Every paid command is appended to results/spend-ledger.jsonl, also when it stops early.
No mixing: a results file holds one settings hash (model, effort, thinking, max_tokens, prompt, schema);
an item whose text changed after its row was written stops the run.
Resume: outputs are append-only JSONL keyed by id; reruns skip finished ids and retry failed ones up to 3
attempts in all. Refusals, cut-off and invalid replies go to the .errors.jsonl file, never to the results.
No refusal fallbacks and no Message Batches: a fallback answers with another model, and the per-request
reservation and stops do not apply to a batch.

Credentials: ANTHROPIC_API_KEY from the shell, else from campaign-coverage/.env, read in code and never
printed. The key is passed to the SDK explicitly with the public base URL, so a stored login or a
redirect variable cannot bill another account; the run refuses if ANTHROPIC_AUTH_TOKEN is set.

Usage:
  python scripts/03_positions.py draft --stage smoke                        # free
  python scripts/03_positions.py draft --stage pilot --dry-run --show 1 --write-samples FILE
  python scripts/03_positions.py draft --stage pilot --max-cost 3 --yes      # after the author's yes
  python scripts/03_positions.py assign --stage pilot --use-draft-lists --dry-run
  python scripts/03_positions.py health draft|assign [--stage S] [--use-draft-lists]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import guard
from .budget_guard import BudgetError, BudgetGuard
from .paths import CLEAN, CONFIG, DATA, ENV, RESOURCES, RESULTS, ROOT

PROMPTS = RESOURCES / "prompts"
KEY_ENV = "ANTHROPIC_API_KEY"
API_BASE = "https://api.anthropic.com"
WORST_CHARS_PER_TOKEN = 3.0      # high on purpose: English runs near 4, and the 5.5 tokenizer counts ~30% more
FORMAT_OVERHEAD_TOKENS = 1000    # structured-output system text and schema (E2 measured ~640)
EST_CHARS_PER_TOKEN = 4.0 / 1.3  # for the printed estimate only
NON_BEHAVIOR = ("price_in", "price_out", "note")

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {"positions": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "label": {"type": "string"},
                       "description": {"type": "string"},
                       "side": {"type": "string", "enum": ["supports the rule", "opposes the rule", "other"]}},
        "required": ["id", "label", "description", "side"], "additionalProperties": False}}},
    "required": ["positions"], "additionalProperties": False,
}


def assign_schema(keys: list[str], pids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {"assignments": {"type": "array", "items": {
            "type": "object",
            "properties": {"comment": {"type": "string", "enum": keys},
                           "positions": {"type": "array", "items": {"type": "string", "enum": pids}}},
            "required": ["comment", "positions"], "additionalProperties": False}}},
        "required": ["assignments"], "additionalProperties": False,
    }


# --- configuration, paths, hashes -----------------------------------------------------------------

def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["positions"]


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def template(part: str) -> str:
    return (PROMPTS / f"positions_{part}.md").read_text(encoding="utf-8")


def out_dir(stage: str) -> Path:
    return RESULTS / ("positions-smoke" if stage == "smoke" else "positions")


def lists_dir(stage: str) -> Path:
    return out_dir(stage) / "lists" if stage == "smoke" else DATA / "positions"


def usage_log(cfg: dict, stage: str) -> Path:
    if stage == "smoke":
        return out_dir(stage) / "usage.jsonl"
    return Path(os.environ.get("CAMPAIGN_COVERAGE_USAGE_LOG") or (ROOT / cfg["usage_log"]).resolve())  # override: tests


def ledger_guard(cfg: dict, log: Path, cap: float | None = None, create: bool = False) -> BudgetGuard:
    """Every line this runner writes carries cost_usd. A line without it (from another tool) is priced at
    the dearest model of step 03, so it can only be overcounted."""
    paid = [m for m in cfg["models"].values() if m.get("price_in") is not None]
    return BudgetGuard(log, str(cap or 1e9), max(m["price_in"] for m in paid), max(m["price_out"] for m in paid),
                       create=create)


def file_stem(part: str, model: str, use_draft: bool) -> str:
    return f"{part}{'-draftlist' if use_draft else ''}.{model}"


def settings_hash(part: str, mcfg: dict) -> str:
    """Everything about a request except the comments: a change starts a new results file."""
    behavior = {k: v for k, v in mcfg.items() if k not in NON_BEHAVIOR}
    return digest({"part": part, "model": behavior, "prompt": template(part),
                   "schema": DRAFT_SCHEMA if part == "draft" else "assign_schema(keys, pids)"})


def item_hash(item: dict) -> str:
    return digest({k: item[k] for k in ("system", "user", "schema")})


# --- data -----------------------------------------------------------------------------------------

def load_docket(docket: str) -> tuple[list[dict], list[dict]]:
    """(distinct comments, one representative per campaign cluster), each sorted by id."""
    lines = (CLEAN / docket / "comments.jsonl").read_text(encoding="utf-8").split("\n")  # not splitlines(): comments hold U+2028
    rows = [json.loads(line) for line in lines if line.strip()]
    by_id = {r["id"]: r for r in rows}
    reps = []
    for c in json.loads((CLEAN / docket / "clusters.json").read_text(encoding="utf-8")):
        rid = c["cluster"] if c["cluster"] in by_id else c["members"][0]
        reps.append({**by_id[rid], "campaign_size": c["size"]})
    distinct = [r for r in rows if r.get("distinct_ok") and r.get("usable", True)]
    return sorted(distinct, key=lambda r: r["id"]), sorted(reps, key=lambda r: r["id"])


def draft_items(cfg: dict) -> list[dict]:
    d_cfg, system = cfg["draft"], template("draft")
    system = system.replace("{positions_min}", str(d_cfg["positions_min"])).replace(
        "{positions_max}", str(d_cfg["positions_max"]))
    items = []
    for docket in cfg["dockets"]:
        distinct, reps = load_docket(docket)
        rng = random.Random(f"{cfg['seed']}:draft:{docket}")
        sample = rng.sample(distinct, min(d_cfg["sample_distinct"], len(distinct)))
        comments = [(r, "individual") for r in sample] + [(r, "CAMPAIGN") for r in reps]
        rng.shuffle(comments)
        body = "\n\n".join(f'<comment n="{n}" kind="{kind}">\n{r["text"]}\n</comment>'
                           for n, (r, kind) in enumerate(comments, 1))
        user = (f"Docket {docket}. {len(comments)} comments follow: {len(sample)} individual comments and "
                f"{len(reps)} campaign letters.\n\n{body}")
        items.append({"id": docket, "docket": docket, "system": system, "user": user, "schema": DRAFT_SCHEMA,
                      "comment_ids": [r["id"] for r, _ in comments]})
    return items


def load_list(stage: str, docket: str, use_draft: bool) -> dict | None:
    path = lists_dir(stage) / docket / ("draft.json" if use_draft else "positions.json")
    if not path.exists():
        return None
    plist = json.loads(path.read_text(encoding="utf-8"))
    if not use_draft and not str(plist.get("checked_by_author") or "").strip():
        sys.exit(f"{path} has no checked_by_author date. Only the author marks a list as checked. Nothing was sent.")
    return plist


def assign_items(cfg: dict, stage: str, use_draft: bool) -> tuple[list[dict], list[str]]:
    a_cfg, items, missing = cfg["assign"], [], []
    for docket in cfg["dockets"]:
        plist = load_list(stage, docket, use_draft)
        if plist is None:
            missing.append(docket)
            continue
        positions = plist["positions"]
        pids = [p["id"] for p in positions]
        system = template("assign").replace(
            "{positions}", "\n".join(f"{p['id']}: {p['label']}. {p['description']}" for p in positions))
        distinct, reps = load_docket(docket)
        comments = distinct + reps
        random.Random(f"{cfg['seed']}:assign:{docket}").shuffle(comments)
        bs = a_cfg["batch_size"]
        for b, k in enumerate(range(0, len(comments), bs), 1):
            chunk = comments[k:k + bs]
            keys = [f"c{j:02d}" for j in range(1, len(chunk) + 1)]
            user = "\n\n".join(f'<comment n="{key}">\n{r["text"]}\n</comment>' for key, r in zip(keys, chunk))
            items.append({"id": f"{docket}-b{b:03d}", "docket": docket, "system": system, "user": user,
                          "schema": assign_schema(keys, pids), "keys": keys,
                          "comment_ids": [r["id"] for r in chunk], "position_ids": pids,
                          "list_sha": digest(positions), "list_kind": "draft" if use_draft else "checked"})
    return items, missing


def select(part: str, stage: str, cfg: dict, items: list[dict]) -> list[dict]:
    """The stage's planned items. Pilot: the configured draft dockets; the first batches of the first docket."""
    if stage != "pilot":
        return items
    if part == "draft":
        return [it for it in items if it["docket"] in cfg["draft"]["pilot_dockets"]]
    first = items[0]["docket"] if items else None
    return [it for it in items if it["docket"] == first][: cfg["assign"]["pilot_batches"]]


# --- requests, validation, cost -------------------------------------------------------------------

def build_request(item: dict, mcfg: dict) -> dict:
    output_config: dict = {"format": {"type": "json_schema", "schema": item["schema"]}}
    if mcfg.get("effort"):
        output_config["effort"] = mcfg["effort"]
    req = {"model": mcfg["model_id"], "max_tokens": mcfg["max_tokens"], "system": item["system"],
           "messages": [{"role": "user", "content": item["user"]}], "output_config": output_config}
    if mcfg.get("thinking"):   # sent explicitly, so a change of the model's default cannot change the run
        req["thinking"] = {"type": mcfg["thinking"]}
    return req


def validate(part: str, item: dict, text: str, cfg: dict) -> tuple[dict | None, list[str]]:
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None, ["reply is not JSON"]
    problems = []
    if part == "draft":
        ps = parsed.get("positions") or []
        lo, hi = cfg["draft"]["positions_min"], cfg["draft"]["positions_max"]
        if not lo <= len(ps) <= hi:
            problems.append(f"{len(ps)} positions, outside {lo}-{hi}")
        if [p.get("id") for p in ps] != [f"P{i}" for i in range(1, len(ps) + 1)]:
            problems.append("ids are not P1..Pn in order")
        if any(not str(p.get("label", "")).strip() or not str(p.get("description", "")).strip() for p in ps):
            problems.append("empty label or description")
    else:
        got = [a.get("comment") for a in parsed.get("assignments") or []]
        if sorted(got) != sorted(item["keys"]):
            missing = sorted(set(item["keys"]) - set(got))
            dup = sorted({k for k in got if got.count(k) > 1})
            problems.append(f"comments missing {missing[:5]} or repeated {dup[:5]}")
        bad = {p for a in parsed.get("assignments") or [] for p in a.get("positions") or []} - set(item["position_ids"])
        if bad:
            problems.append(f"unknown position ids {sorted(bad)}")
    return parsed, problems


def price(mcfg: dict, tin: float, tout: float) -> float:
    if mcfg.get("price_in") is None:
        return 0.0
    return (tin * mcfg["price_in"] + tout * mcfg["price_out"]) / 1e6


def worst_input_tokens(item: dict) -> float:
    return 2 * ((len(item["system"]) + len(item["user"])) / WORST_CHARS_PER_TOKEN + FORMAT_OVERHEAD_TOKENS)


def worst_case(mcfg: dict, item: dict) -> float:
    return price(mcfg, worst_input_tokens(item), mcfg["max_tokens"])


def estimate_per_item(part: str, cfg: dict, mcfg: dict, items: list[dict], rows: list[dict]) -> tuple[float, str]:
    if len(rows) >= guard.MIN_OWN_ROWS:
        tin = sum(r["usage"]["input_tokens"] for r in rows) / len(rows)
        tout = sum(r["usage"]["output_tokens"] for r in rows) / len(rows)
        return price(mcfg, tin, tout), f"mean of {len(rows)} logged rows"
    if not items:
        return 0.0, "nothing to run"
    tin = sum((len(it["system"]) + len(it["user"])) / EST_CHARS_PER_TOKEN + 700 for it in items) / len(items)
    tout = cfg[part]["assumed_output_tokens"]
    return price(mcfg, tin, tout), f"rough: characters/4 x 1.3, {tout} output tokens assumed"


# --- callers --------------------------------------------------------------------------------------

def load_key() -> tuple[str | None, str]:
    """(key, label). The shell wins over .env. The value is never printed; only the label is."""
    if os.environ.get(KEY_ENV):
        return os.environ[KEY_ENV], f"{KEY_ENV} from the shell (value not shown)"
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip() == KEY_ENV and v.strip().strip("'\""):
                return v.strip().strip("'\""), f"{KEY_ENV} from campaign-coverage/.env (value not shown)"
    return None, f"no {KEY_ENV} in the shell or campaign-coverage/.env"


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def scripted_caller(policy: str = "ok"):
    """Free stand-in for the API, for the smoke stage and the tests. Policies: ok, invalid, refuse,
    truncate, server_error, auth_error, wrong_model."""
    count = {"n": 0}
    lock = threading.Lock()

    def call(item: dict, request: dict):
        with lock:
            count["n"] += 1
        if policy == "server_error":
            raise guard_error(500)
        if policy == "auth_error":
            raise guard_error(401)
        if "keys" in item:
            payload = {"assignments": [{"comment": k, "positions": item["position_ids"][:1]} for k in item["keys"]]}
            if policy == "invalid":
                payload["assignments"] = payload["assignments"][1:]
        else:
            payload = {"positions": [{"id": f"P{i}", "label": f"Scripted position {i}",
                                      "description": f"The comment states scripted stance {i}.",
                                      "side": "other"} for i in range(1, 9)]}
            if policy == "invalid":
                payload["positions"] = payload["positions"][:3]
        stop = {"refuse": "refusal", "truncate": "max_tokens"}.get(policy, "end_turn")
        text = "" if policy == "refuse" else json.dumps(payload)
        n_in = int((len(item["system"]) + len(item["user"])) / 4)
        return _Obj(content=[_Obj(type="text", text=text)], stop_reason=stop, stop_details=None,
                    model="another-model" if policy == "wrong_model" else request["model"],
                    usage=_Obj(input_tokens=n_in, output_tokens=len(text) // 4 + 50,
                               cache_creation_input_tokens=0, cache_read_input_tokens=0),
                    _request_id=f"scripted-{item['id']}-{count['n']}")
    return call


class ScriptedError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"scripted HTTP {status_code}")
        self.status_code = status_code


def guard_error(status: int) -> ScriptedError:
    return ScriptedError(status)


def make_caller(mcfg: dict):
    if mcfg["provider"] == "scripted":
        return scripted_caller(mcfg.get("policy", "ok"))
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        sys.exit("ANTHROPIC_AUTH_TOKEN is set in this shell; the SDK could send it and bill another account. "
                 "Unset it first. Nothing was sent.")
    key, label = load_key()
    if not key:
        sys.exit(f"{label}. Nothing was sent.")
    import anthropic
    client = anthropic.Anthropic(api_key=key, base_url=API_BASE, max_retries=4, timeout=600)  # SDK retries 408/409/429/5xx

    def call(item: dict, request: dict):
        return client.messages.create(**request)
    return call


# --- running --------------------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file; a half-written last line (an interrupted write) is skipped, so it reruns."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").split("\n"):  # not splitlines(): replies may hold U+2028
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def pending(items: list[dict], rows: list[dict], errors: list[dict], shash: str, out_path: Path,
            max_attempts: int) -> tuple[list[dict], set, set]:
    if other := {r.get("settings_hash") for r in rows} - {shash}:
        sys.exit(f"{out_path} holds rows written with other settings {sorted(map(str, other))}. Move it aside "
                 "rather than mixing settings in one file. Nothing was sent.")
    by_id = {it["id"]: it for it in items}
    if changed := [r["id"] for r in rows if r["id"] in by_id and r.get("item_hash") != item_hash(by_id[r["id"]])]:
        sys.exit(f"{len(changed)} rows in {out_path} were run on different input (e.g. {changed[0]}). "
                 "Move the file aside. Nothing was sent.")
    done = {r["id"] for r in rows}
    attempts: dict[str, int] = {}
    for e in errors:
        if not e.get("fatal"):
            attempts[e["id"]] = attempts.get(e["id"], 0) + 1
    exhausted = {i for i, n in attempts.items() if n >= max_attempts and i not in done}
    return [it for it in items if it["id"] not in done and it["id"] not in exhausted], done, exhausted


def provenance(mcfg: dict) -> dict:
    try:
        import anthropic
        sdk = anthropic.__version__
    except ImportError:
        sdk = None
    return {"runner_sha": sha_file(Path(__file__)), "guard_sha": sha_file(Path(guard.__file__)),
            "sdk": sdk, "python": platform.python_version(), "platform": platform.platform()}


def write_list(stage: str, item: dict, parsed: dict, row: dict) -> Path:
    """The AI-drafted list, beside the data. Never overwrites: a second draft gets the request id in its name."""
    folder = lists_dir(stage) / item["docket"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "draft.json"
    if path.exists():
        path = folder / f"draft.{row['request_id']}.json"
    record = {
        "docket": item["docket"],
        "made_by": row["served_model"],
        "made_by_note": "AI-drafted by the model named in made_by; NOT checked by the author. The author checks "
                        "it and saves positions.json with checked_by_author set.",
        "made_at": row["time"], "request_id": row["request_id"], "prompt_version": row["prompt_version"],
        "settings": {k: row[k] for k in ("effort", "thinking", "max_tokens")},
        "sample_comment_ids": item["comment_ids"],
        "positions": parsed["positions"],
        "checked_by_author": None,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def run(args, caller=None) -> int:
    cfg = config()
    part, stage = args.part, args.stage
    model = "scripted" if stage == "smoke" else (args.model or cfg[part]["model"])
    mcfg = dict(cfg["models"][model])
    if getattr(args, "policy", None):
        mcfg["policy"] = args.policy
    paid = mcfg.get("price_in") is not None
    if stage == "smoke" and paid:
        sys.exit("the smoke stage uses the scripted model only")
    if stage != "smoke" and not paid:
        sys.exit(f"{model} has no prices; pilot and main use priced models only")
    if args.use_draft_lists and part == "assign" and stage == "main":
        sys.exit("--use-draft-lists is for the pilot only: main labels only against author-checked lists")

    if part == "draft":
        all_items, missing = draft_items(cfg), []
    else:
        all_items, missing = assign_items(cfg, stage, args.use_draft_lists)
    planned = select(part, stage, cfg, all_items)
    if not planned:
        kind = "draft" if args.use_draft_lists else "author-checked"
        sys.exit(f"no {kind} position lists found for {', '.join(missing) or 'any docket'}; nothing to run")
    if missing:
        print(f"note: no list yet for {', '.join(missing)}; their batches are not planned")
    if part == "assign" and mcfg.get("price_in") and model == "claude-haiku-5-5":
        top = max(worst_input_tokens(it) for it in planned)
        if top > cfg["assign"]["max_input_tokens"]:
            sys.exit(f"a request could reach {top:,.0f} input tokens, past the 100K price tier; lower batch_size")

    folder = out_dir(stage)
    stem = file_stem(part, model, args.use_draft_lists and part == "assign")
    out_path, err_path = folder / f"{stem}.jsonl", folder / f"{stem}.errors.jsonl"
    shash = settings_hash(part, mcfg)
    rows, errors = load_jsonl(out_path), load_jsonl(err_path)
    todo, done, exhausted = pending(planned, rows, errors, shash, out_path, cfg["max_attempts"])
    if args.limit:
        todo = todo[: args.limit]
    per_item, basis = estimate_per_item(part, cfg, mcfg, todo or planned, rows)
    worst = [worst_case(mcfg, it) for it in todo]
    log = usage_log(cfg, stage)
    spent_before = 0.0
    if log.exists():
        try:
            spent_before = float(ledger_guard(cfg, log).spent())
        except BudgetError as exc:
            sys.exit(f"cannot count spend so far: {exc}. Nothing was sent.")
    _, key_label = load_key() if paid else (None, "not needed (scripted)")
    print(f"step 03 {part}, stage {stage}, model {model} ({mcfg['model_id']}), settings {shash}")
    print(f"  planned {len(planned)}, done {len(done & {it['id'] for it in planned})}, to run {len(todo)}, "
          f"gave up after {cfg['max_attempts']} attempts {len(exhausted)}")
    print(f"  estimate ${per_item * len(todo):.4f} ({basis}); worst case if every reply hit max_tokens "
          f"${sum(worst):.4f}; step 03 spend so far ${spent_before:.4f} (usage log {log})")
    print(f"  key: {key_label}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.planned-{stage}.txt").write_text("".join(it["id"] + "\n" for it in planned), encoding="utf-8")

    if args.dry_run:
        if args.write_samples:
            by_len = sorted(planned, key=lambda it: len(it["user"]))
            samples = [by_len[0], by_len[-1]] if len(by_len) > 1 else by_len
            Path(args.write_samples).parent.mkdir(parents=True, exist_ok=True)
            with open(args.write_samples, "w", encoding="utf-8") as fh:
                for it in samples:
                    fh.write(json.dumps(build_request(it, mcfg)) + "\n")
            print(f"  wrote {len(samples)} sample requests (shortest and longest) to {args.write_samples}")
        for it in planned[: args.show]:
            req = build_request(it, mcfg)
            req["messages"][0]["content"] = req["messages"][0]["content"][:1500] + " [...]"
            print(json.dumps(req, indent=1, ensure_ascii=False)[:6000])
        print("dry run: nothing was sent")
        return 0
    if not todo:
        print("nothing to run")
        return 0

    cap = None
    if paid:
        if args.max_cost is None:
            sys.exit("This run calls a paid model. Nothing was sent. Set a hard cap with --max-cost USD.")
        if args.max_cost > cfg["cap_usd_approved"]:
            sys.exit(f"--max-cost ${args.max_cost:.2f} is above the approved ${cfg['cap_usd_approved']:.2f}. "
                     "A higher cap needs the author's new approval. Nothing was sent.")
        if not args.yes:
            sys.exit("Not confirmed. Nothing was sent. Pass --yes only after the author approved this run and cap.")
        cap = args.max_cost
        if spent_before >= cap:
            sys.exit(f"step 03 has already spent ${spent_before:.4f} of the ${cap:.2f} cap. Nothing was sent.")

    caller = caller or make_caller(mcfg)
    log.parent.mkdir(parents=True, exist_ok=True)
    bg = ledger_guard(cfg, log, cap, create=True)
    budget = guard.Budget(cap)
    budget.spent = spent_before
    prov = provenance(mcfg)
    prompt_version = digest(template(part))
    stop = threading.Event()
    lock = threading.Lock()
    summary = {"ok": 0, "errors": 0, "cost": 0.0, "tokens_in": 0, "tokens_out": 0, "cap_reached": False,
               "fatal": None, "failure_streak": False, "cost_drift": False, "interrupted": False, "skipped": 0,
               "rows_written": 0}
    state = {"in_row": 0}

    def work(item: dict):
        if stop.is_set():
            return "skipped", item, None
        reserve = worst_case(mcfg, item)
        if not budget.reserve(reserve):
            stop.set()
            return "cap", item, None
        started = time.monotonic()
        try:
            resp = caller(item, build_request(item, mcfg))
        except Exception as exc:  # noqa: BLE001 - classified in handle()
            budget.settle(reserve, 0.0)
            return "error", item, exc
        u = resp.usage
        if (getattr(u, "cache_creation_input_tokens", 0) or 0) or (getattr(u, "cache_read_input_tokens", 0) or 0):
            # not requested; price at the input rate would undercount writes, so count them at 1.25x
            tin = u.input_tokens + 1.25 * (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
        else:
            tin = u.input_tokens
        actual = price(mcfg, tin, u.output_tokens)
        budget.settle(reserve, actual)
        if paid:  # the spend is logged before anything else, so a crash cannot lose it
            bg.record(item["id"], u, cost_usd=round(actual, 8), part=part, stage=stage, model=mcfg["model_id"],
                      served_model=getattr(resp, "model", None), request_id=getattr(resp, "_request_id", None))
        return "ok", item, (resp, actual, time.monotonic() - started)

    def handle(result, out, err) -> None:
        kind, item, payload = result
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if kind in ("skipped", "cap"):
            summary["skipped"] += 1
            summary["cap_reached"] |= kind == "cap"
            return

        def error(rec: dict, fatal: str | None = None) -> None:
            err.write(json.dumps({"id": item["id"], "time": now, "fatal": fatal, **rec}) + "\n")
            err.flush()
            summary["errors"] += 1
            if fatal:
                summary["fatal"] = summary["fatal"] or fatal
                stop.set()
            else:
                state["in_row"] += 1
                if state["in_row"] >= guard.MAX_CONSECUTIVE_FAILURES:
                    summary["failure_streak"] = True
                    stop.set()

        if kind == "error":
            exc = payload
            error({"error": type(exc).__name__, "status": getattr(exc, "status_code", None),
                   "message": str(exc)[:500]}, guard.fatal_reason(exc))
            return
        resp, actual, latency = payload
        summary["cost"] += actual
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
        served = getattr(resp, "model", None)
        rid = getattr(resp, "_request_id", None) or getattr(resp, "id", None)
        base = {"stop_reason": resp.stop_reason, "served_model": served, "request_id": rid,
                "cost_usd": round(actual, 8), "raw": text[:20000]}
        if served and not str(served).startswith(mcfg["model_id"]):
            error({"error": "served_model_mismatch", **base}, f"served by {served}, not {mcfg['model_id']}")
            return
        if resp.stop_reason == "refusal":
            sd = getattr(resp, "stop_details", None)
            error({"error": "refusal", "refusal_category": getattr(sd, "category", None), **base})
            return
        if resp.stop_reason != "end_turn":
            error({"error": f"stop_reason {resp.stop_reason}", **base})
            return
        parsed, problems = validate(part, item, text, cfg)
        if problems:
            error({"error": "invalid", "problems": problems, **base})
            return
        state["in_row"] = 0
        row = {
            "id": item["id"], "part": part, "stage": stage, "docket": item["docket"],
            "model": model, "model_id": mcfg["model_id"], "served_model": served,
            "made_by": served, "made_by_note": "AI-made: labels/positions produced by the model in made_by",
            "thinking": mcfg.get("thinking"), "effort": mcfg.get("effort"), "max_tokens": mcfg["max_tokens"],
            "sampling": "provider default (Claude 5.5 models reject non-default sampling parameters)",
            "seed": cfg["seed"], "prompt_version": prompt_version, "settings_hash": shash, "item_hash": item_hash(item),
            "request_id": rid, "time": now, "latency_s": round(latency, 2), "stop_reason": resp.stop_reason,
            "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
            "cost_usd": round(actual, 8), "raw": text, "provenance": prov,
        }
        if part == "assign":
            ids = dict(zip(item["keys"], item["comment_ids"]))
            row.update({"list_kind": item["list_kind"], "list_sha": item["list_sha"],
                        "labels": {ids[a["comment"]]: a["positions"] for a in parsed["assignments"]}})
        else:
            row["list_file"] = str(write_list(stage, item, parsed, row))
            row["n_positions"] = len(parsed["positions"])
        out.write(json.dumps(row) + "\n")  # ASCII-escaped: U+2028 in a reply cannot split the line
        out.flush()
        os.fsync(out.fileno())
        summary["ok"] += 1
        summary["rows_written"] += 1
        summary["tokens_in"] += resp.usage.input_tokens
        summary["tokens_out"] += resp.usage.output_tokens
        if paid and summary["ok"] >= guard.DRIFT_MIN_ROWS and not summary["cost_drift"]:
            if summary["cost"] / summary["ok"] > guard.COST_DRIFT * per_item:
                summary["cost_drift"] = True
                stop.set()
        if args.simulate_crash_after and summary["rows_written"] >= args.simulate_crash_after:
            print(f"  simulated crash after {summary['rows_written']} rows (resume test)", flush=True)
            os._exit(137)

    def work_and_record(item, out, err) -> None:
        result = work(item)
        with lock:   # recorded in the worker, so a stop takes effect before the next request is sent
            handle(result, out, err)

    workers = max(1, min(args.workers or cfg["workers"], len(todo)))
    started = time.monotonic()
    with out_path.open("a", encoding="utf-8") as out, err_path.open("a", encoding="utf-8") as err:
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = [pool.submit(work_and_record, it, out, err) for it in todo]
        try:
            for n, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if n % max(10, len(todo) // 10) == 0 and n < len(todo) and not stop.is_set():
                    print(f"  {n}/{len(todo)} done, {summary['errors']} errors, ${summary['cost']:.4f}, "
                          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
        except KeyboardInterrupt:
            stop.set()
            summary["interrupted"] = True
            summary["skipped"] += sum(f.cancel() for f in futures)
            print("\n  INTERRUPTED: queued requests cancelled; waiting for those in flight so their paid "
                  "results are kept (Ctrl-C again abandons them; they may still be billed)")
            try:
                pool.shutdown(wait=True)
            except KeyboardInterrupt:
                pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    if paid:
        guard.record_spend(RESULTS / "spend-ledger.jsonl", {
            "step": "03", "part": part, "stage": stage, "model": mcfg["model_id"], "cap": cap,
            "spent_before": round(spent_before, 6), "cost": round(summary["cost"], 6), "ok": summary["ok"],
            "errors": summary["errors"], "skipped": summary["skipped"], "fatal": summary["fatal"],
            "cap_reached": summary["cap_reached"], "failure_streak": summary["failure_streak"],
            "cost_drift": summary["cost_drift"], "interrupted": summary["interrupted"]})
    print(f"  finished: {summary['ok']} ok, {summary['errors']} errors, {summary['skipped']} not sent, "
          f"${summary['cost']:.4f} this command, {(time.monotonic() - started) / 60:.1f} min")
    for flag, msg in (("fatal", f"STOPPED: {summary['fatal']}"), ("failure_streak", "STOPPED: ten failures in a row"),
                      ("cost_drift", "STOPPED: replies cost more than 1.5x the estimate; rerun shows a new estimate"),
                      ("cap_reached", "STOPPED: the next request could pass the cap")):
        if summary[flag]:
            print(f"  {msg}")
    return 1 if summary["fatal"] or summary["failure_streak"] or summary["cost_drift"] else 0


def health(args) -> int:
    """Planned against stored, failures by kind, served models, tokens and cost. Shows no position counts."""
    cfg = config()
    model = "scripted" if args.stage == "smoke" else (args.model or cfg[args.part]["model"])
    folder = out_dir(args.stage)
    stem = file_stem(args.part, model, args.use_draft_lists and args.part == "assign")
    rows, errors = load_jsonl(folder / f"{stem}.jsonl"), load_jsonl(folder / f"{stem}.errors.jsonl")
    planned_file = folder / f"{stem}.planned-{args.stage}.txt"
    planned = planned_file.read_text().split() if planned_file.exists() else []
    ids = [r["id"] for r in rows]
    kinds: dict[str, int] = {}
    for e in errors:
        kinds[e.get("error", "?")] = kinds.get(e.get("error", "?"), 0) + 1
    print(f"{stem} ({args.stage}): planned {len(planned)}, stored {len(set(ids))}, duplicates {len(ids) - len(set(ids))}, "
          f"missing {len(set(planned) - set(ids))}")
    print(f"  errors by kind: {kinds or 'none'}; fatal: {[e['fatal'] for e in errors if e.get('fatal')] or 'none'}")
    print(f"  served models: {sorted({str(r.get('served_model')) for r in rows}) or 'none'}; "
          f"settings hashes: {sorted({r.get('settings_hash') for r in rows})}")
    if rows:
        n = len(rows)
        print(f"  mean tokens in {sum(r['usage']['input_tokens'] for r in rows) / n:,.0f}, "
              f"out {sum(r['usage']['output_tokens'] for r in rows) / n:,.0f}; "
              f"mean latency {sum(r['latency_s'] for r in rows) / n:.1f} s; cost of stored rows "
              f"${sum(r['cost_usd'] for r in rows):.4f}")
    log = usage_log(cfg, args.stage)
    if log.exists():
        total = float(ledger_guard(cfg, log).spent())
        print(f"  step 03 spend in the usage log: ${total:.4f} of the approved ${cfg['cap_usd_approved']:.2f}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Step 03: position lists (draft) and position labels (assign).")
    ap.add_argument("part", choices=["draft", "assign", "health"])
    ap.add_argument("health_part", nargs="?", choices=["draft", "assign"])
    ap.add_argument("--stage", choices=["smoke", "pilot", "main"], default="pilot")
    ap.add_argument("--model")
    ap.add_argument("--use-draft-lists", action="store_true", help="assign against unchecked drafts (pilot only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--write-samples")
    ap.add_argument("--max-cost", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--policy", help="scripted model behaviour (smoke and tests only)")
    ap.add_argument("--simulate-crash-after", type=int, help="resume test: exit hard after N rows")
    args = ap.parse_args(argv)
    if args.policy and args.stage != "smoke":
        ap.error("--policy applies to the scripted smoke stage only")
    if args.part == "health":
        if not args.health_part:
            ap.error("health needs draft or assign")
        args.part = args.health_part
        return health(args)
    return run(args)
