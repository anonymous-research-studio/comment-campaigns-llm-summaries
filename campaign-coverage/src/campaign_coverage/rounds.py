"""Step 04 main run: write, check, rewrite, assemble, and draw the author's G2 sample (author's decision, Dec 10, 2026:
"main run with random 20-copy read, build the rewrite step").

Each target needs 19 copies (slots 1-19). Round 1 writes all 19 with prompt v3 (T02's round 1 is the prompt-v3
pilot). The frozen checker (fidelity.py, checker-v2) then reads every new copy. A slot fails if the checker fails
it, the reply check flagged it (length, repeat, personal detail), its copy is missing, or the author failed it (T02's
blind read). Round n+1 asks for exactly the failing slots, showing the passing copies so the new ones differ, and
the checker reads only the new copies. After the last round (config "max_rounds"), a slot still failing keeps its
last copy and is marked unresolved for the author to decide.

Money: every paid command takes --main-cap USD, the one cap the author approved for the whole main run. The first
paid command writes main-cap.json (ledger total at the start plus the approved cap); every later command must name
the same cap, and the run library refuses any request that could take the ledger past that total.

Retries (added Dec 11, 2026, author's approval: "retry T06 under the main-run cap ... don't waste money"): a target
whose round-n write used up its 3 attempts gets single requests, each in its own folder (the run library's canary
stage: one item, one attempt, so a failure costs one request), leaving the round's frozen manifest untouched. A
rejected retry reply is kept in invalid-replies.jsonl (AI-made text) so its cause can be read before paying again.

Author's read of unresolved copies (Dec 11, 2026): data/paraphrases/author-unresolved-read.json holds the author's
verdicts (AI-assisted judgments) on copies still failing after the last round, each tied to the copy's round and
text digest. A pass clears the slot (the copy stays); a fail keeps it failing, and `author-rewrite` sends one request
for that target's failing slots, all of which must be author fails; the checker then reads the new copies.

The checker is frozen: this file calls fidelity.build / fidelity.check without changing fidelity.py, and every
command that sends anything first checks checker-freeze.json.

Usage (from campaign-coverage/):
  python scripts/04_rounds.py status
  python scripts/04_rounds.py samples N --out FILE                 # free: request bodies for the preflight
  python scripts/04_rounds.py write N --main-cap USD --yes [--simulate-crash-after 1]
  python scripts/04_rounds.py check N --main-cap USD --yes
  python scripts/04_rounds.py retry-write N TARGET --main-cap USD --yes   # one request, for a target whose round-N
  python scripts/04_rounds.py retry-check N TARGET --main-cap USD --yes   # write used up its attempts (see below)
  python scripts/04_rounds.py author-rewrite --target T --main-cap USD --yes   # one rewrite of the author's fails
  python scripts/04_rounds.py assemble                             # free: data/paraphrases/final/<target>.json
  python scripts/04_rounds.py g2-sample                            # free: 20 random copies the author has not read
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from . import fidelity as F
from . import paraphrase as P

R = P.R


def pc() -> dict:
    return P.config()


def fc() -> dict:
    return F.config()


def study() -> Path:
    return P.study_dir(pc())


# --- where each round lives -----------------------------------------------------------------------

def write_settings(n: int) -> dict:
    c = pc()
    return P.settings(c) if n == 1 else P.settings(c, f"{c['revision']}/r{n}")


def write_folder(n: int, stage: str = "main") -> Path:
    return R.output_folder(study(), stage, write_settings(n))


def check_phase(n: int, stage: str) -> str:
    return "pilot" if stage == "pilot" else f"main-r{n}"


def check_folder(n: int, stage: str) -> Path:
    return R.output_folder(study(), "pilot" if stage == "pilot" else "main", F.settings(fc(), check_phase(n, stage)))


def base_items() -> dict[str, dict]:
    return {it["target"]: it for it in P.round1_items(pc(), P.load_seeds(pc()))}


def round1_rows() -> dict[str, dict]:
    """T02's round 1 is the prompt-v3 pilot; the other targets' round 1 is the main run's first write."""
    out = {}
    for stage in ("pilot", "main"):
        for r in R.rows(write_folder(1, stage) / "outputs.jsonl"):
            out[r["id"].split("-")[0]] = dict(r, stage=stage)
    return out


def author_fails(target: str, prompt_version: str) -> set[int]:
    path = P.OUT / f"{target}.json"
    if not path.exists():
        return set()
    d = json.loads(path.read_text(encoding="utf-8"))
    read = d.get("author_read")
    if not read or d.get("prompt_version") != prompt_version:
        return set()
    return {c["copy"] for c in read["copies"] if c["verdict"] == "fail"}


def author_read_texts() -> set[str]:
    """Every copy text the author has read, so the G2 sample draws only copies they have not seen."""
    seen = set()
    for path in list(P.OUT.glob("*.json")) + list((P.OUT / "rejected").glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if d.get("author_read"):
            seen |= {P.normalized(t) for t in d["copies"]}
    return seen


# --- the state of every target, replayed from the records -----------------------------------------

def verdicts_for(folder: Path, iid: str) -> list[dict] | None:
    for r in R.rows(folder / "outputs.jsonl"):
        if r["id"] == iid:
            return r["answer"]["verdicts"]
    return None


MAX_RETRIES = 3


def retry_settings(n: int, target: str, m: int, kind: str) -> dict:
    c = pc()
    if kind == "write":
        return P.settings(c, f"{c['revision']}/r{n}/{target}-retry{m}")
    return F.settings(fc(), f"main-r{n}/{target}-retry{m}")


def retry_folder(n: int, target: str, m: int, kind: str) -> Path:
    return R.output_folder(study(), "canary", retry_settings(n, target, m, kind))


def write_row(n: int, target: str) -> dict | None:
    """The round-n write for one target: from the round's folder, else from its retry folders."""
    iid = f"{target}-r{n}"
    for folder in [write_folder(n)] + [retry_folder(n, target, m, "write") for m in range(1, MAX_RETRIES + 1)]:
        for r in R.rows(folder / "outputs.jsonl"):
            if r["id"] == iid:
                return r
    return None


def round_verdicts(n: int, target: str) -> list[dict] | None:
    iid = f"{target}-r{n}"
    for folder in [check_folder(n, "main")] + [retry_folder(n, target, m, "check") for m in range(1, MAX_RETRIES + 1)]:
        v = verdicts_for(folder, iid)
        if v is not None:
            return v
    return None


UNRESOLVED_READ = "author-unresolved-read.json"
EDITS = "approved-edits.json"


def approved_edits() -> list[dict]:
    path = P.OUT / EDITS
    return json.loads(path.read_text(encoding="utf-8"))["edits"] if path.exists() else []


def apply_edits(target: str, slots: list[dict], edits: list[dict]) -> None:
    """An edit the author approved replaces the exact copy it was made from (same round, same text)."""
    for e in edits:
        if e["target"] != target:
            continue
        s = slots[e["slot"] - 1]
        if s["round"] == e["round"] and F.sha(s["text"] or "") == e["original_sha256"]:
            s["text"] = e["text"]
            s["edited"] = {k: e[k] for k in ("edited_by", "what", "approved")}


def unresolved_reads() -> list[dict]:
    path = P.OUT / UNRESOLVED_READ
    return json.loads(path.read_text(encoding="utf-8"))["copies"] if path.exists() else []


def apply_reads(target: str, slots: list[dict], reads: list[dict]) -> None:
    """The author's verdict applies only to the exact copy read (same round, same text)."""
    for a in reads:
        if a["target"] != target:
            continue
        s = slots[a["slot"] - 1]
        if s["round"] != a["round"] or F.sha(s["text"] or "") != a["text_sha256"] or s.get("author_read"):
            continue
        s["author_read"] = a["verdict"]
        s["author"] = a["verdict"]
        if a["verdict"] == "pass":
            s["fail"] = []
        else:
            s["fail"].append("author: fail (unresolved read): " + "; ".join(a["reasons"]))


def states(limit: int | None = None) -> dict[str, dict]:
    """{target: {"slots": [...19], "round": last round applied, "checked": bool, "stage": round-1 stage}}, replayed
    from the stored records, rounds after `limit` ignored. Round n replaces exactly the slots failing after round n-1."""
    base, r1, reads, edits = base_items(), round1_rows(), unresolved_reads(), approved_edits()
    out = {}
    for target, it in base.items():
        row = r1.get(target)
        if not row:
            out[target] = {"slots": [], "round": 0, "checked": False, "stage": None}
            continue
        k = it["k"]
        slots = [{"slot": i + 1, "text": None, "round": 1, "fail": ["missing"], "checker": None, "author": None}
                 for i in range(k)]
        copies, flags = row["answer"]["copies"], row["answer"]["flags"]
        for i, t in enumerate(copies[:k]):
            slots[i].update(text=t, fail=list(flags.get(str(i), [])))
        v = verdicts_for(check_folder(1, row["stage"]), row["id"])
        checked = v is not None
        if checked:
            for x in v:
                s = slots[x["copy"] - 1]
                s["checker"] = x["verdict"]
                if x["verdict"] == "fail":
                    s["fail"] += [f"checker: {y}" for y in x["reasons"]]
        for n in author_fails(target, row["prompt_version"]):
            slots[n - 1]["author"] = "fail"
            slots[n - 1]["fail"].append("author: fail (blind read)")
        apply_edits(target, slots, edits)
        apply_reads(target, slots, reads)
        last = 1
        n = 2
        while True:
            r = write_row(n, target)
            if not r or not checked or (limit is not None and n > limit):
                break
            replaced = failing(slots)
            new, nflags = r["answer"]["copies"], r["answer"]["flags"]
            for j, slot_no in enumerate(replaced):
                s = slots[slot_no - 1]
                if j < len(new):
                    s.update(text=new[j], round=n, fail=list(nflags.get(str(j), [])), checker=None, author=None, author_read=None, edited=None)
                else:
                    s.update(round=n, fail=["missing"], checker=None, author=None, author_read=None, edited=None)
            v = round_verdicts(n, target)
            checked = v is not None
            if checked:
                for x in v:
                    s = slots[replaced[x["copy"] - 1] - 1]
                    s["checker"] = x["verdict"]
                    if x["verdict"] == "fail":
                        s["fail"] += [f"checker: {y}" for y in x["reasons"]]
                apply_edits(target, slots, edits)
                apply_reads(target, slots, reads)
            last = n
            n += 1
        out[target] = {"slots": slots, "round": last, "checked": checked, "stage": row["stage"]}
    return out


def failing(slots: list[dict]) -> list[int]:
    return [s["slot"] for s in slots if s["fail"]]


def rewrite_item(target: str, n: int, slots: list[dict], base: dict) -> dict:
    """Round n asks for exactly the failing slots, in slot order, and shows the copies that passed."""
    fail = failing(slots)
    item = dict(base, id=f"{target}-r{n}", k=len(fail), slots=fail,
                accepted=[s["text"] for s in slots if not s["fail"] and s["text"]])
    item["scripted_reply"] = P.scripted(item)
    return item


# --- items for each command -----------------------------------------------------------------------

def write_items(n: int) -> list[dict]:
    """Round 1: every target without a round-1 copy set (T02's came from the pilot). Round n: every target whose
    round n-1 is checked and has failing slots, rebuilt from the records, so a restart resumes the same items."""
    if n == 1:
        return P.stage_items(pc(), "main")
    if n > pc()["max_rounds"]:
        raise R.Stop(f"Round {n} is past max_rounds {pc()['max_rounds']}; unresolved slots go to the author")
    base, items = base_items(), []
    for target, s in states(limit=n - 1).items():
        if s["round"] != n - 1:
            continue
        if not s["checked"]:
            raise R.Stop(f"{target}: round {n - 1} is not checked yet; run `check {n - 1}` first")
        if failing(s["slots"]):
            items.append(rewrite_item(target, n, s["slots"], base[target]))
    return items


def check_items(n: int) -> list[dict]:
    st, base, items = states(), base_items(), []
    for target, s in st.items():
        if n == 1:
            if s["stage"] != "main" or not s["round"]:
                continue
            row = round1_rows()[target]
            copies = row["answer"]["copies"]
        else:
            rows = [r for r in R.rows(write_folder(n) / "outputs.jsonl") if r["id"] == f"{target}-r{n}"]
            if not rows:
                continue
            row, copies = rows[0], rows[0]["answer"]["copies"]
        b = base[target]
        items.append(F.item(target, b["docket"], b["seed_id"], copies, f"round {n} write", row["prompt_version"],
                            f"{target}-r{n}"))
    return items


# --- the one main-run cap -------------------------------------------------------------------------

def cap_path() -> Path:
    return F.run_dir() / "main-cap.json"


def main_cap(approved: float | None) -> Decimal:
    if approved is None or approved <= 0:
        raise R.Stop("A paid command needs --main-cap USD (the one cap the author approved for the whole main run)")
    led = P.ledger(pc())
    with R.lock(led.lockfile):
        spent, held = led.balance()
    path = cap_path()
    if not path.exists():
        if held:
            raise R.Stop(f"${held} is held by another run; reconcile before the main run starts")
        path.write_text(json.dumps({"approved_usd": str(approved), "start_spent_usd": str(spent),
                                    "at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n", encoding="utf-8")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if Decimal(rec["approved_usd"]) != Decimal(str(approved)):
        raise R.Stop(f"main-cap.json holds the approved cap ${rec['approved_usd']}; a different cap needs the author's "
                     "new approval and a new main-cap.json")
    total = Decimal(rec["start_spent_usd"]) + Decimal(rec["approved_usd"])
    if total > Decimal(str(pc()["claude_ceiling_usd"])):
        raise R.Stop("The main-run cap would pass the Claude ceiling in config.json")
    if spent + held >= total:
        raise R.Stop(f"The main-run cap is used up: ${spent + held:.4f} of ${total:.4f}")
    return total


# --- paid commands --------------------------------------------------------------------------------

def write(n: int, cap_usd: float | None, yes: bool, crash: int | None = None, client=None) -> dict:
    F.assert_frozen(fc())
    items = write_items(n)
    cap = main_cap(cap_usd)
    P.load_key()
    return R.execute(study(), write_settings(n), items, P.build, P.check, stage="main", yes=yes, cap=cap,
                     simulate_crash_after=crash, client=client)


def check(n: int, cap_usd: float | None, yes: bool, crash: int | None = None, client=None) -> dict:
    F.assert_frozen(fc())
    items = check_items(n)
    cap = main_cap(cap_usd)
    P.load_key()
    return R.execute(study(), F.settings(fc(), check_phase(n, "main")), items, F.build, F.check, stage="main",
                     yes=yes, cap=cap, simulate_crash_after=crash, client=client)


def next_retry(n: int, target: str, kind: str) -> int:
    """The first retry number with no folder yet; earlier retries must have failed (no output)."""
    for m in range(1, MAX_RETRIES + 1):
        folder = retry_folder(n, target, m, kind)
        if not (folder / "manifest.jsonl").exists():
            return m
        if R.rows(folder / "outputs.jsonl"):
            raise R.Stop(f"{target}: retry {m} of the round-{n} {kind} already succeeded")
    raise R.Stop(f"{target}: {MAX_RETRIES} retries of the round-{n} {kind} used; ask the author before more")


def keep_rejected_text(check_fn):
    def wrapped(item: dict, text: str):
        try:
            return check_fn(item, text)
        except ValueError as exc:
            R.append(F.run_dir() / "invalid-replies.jsonl",
                     {"at": datetime.now(timezone.utc).isoformat(), "id": item["id"], "error": str(exc),
                      "made_by": "AI-made reply (the request's model); kept to read why it was rejected", "text": text})
            raise
    return wrapped


def retry_write(n: int, target: str, cap_usd: float | None, yes: bool, client=None) -> dict:
    F.assert_frozen(fc())
    if not 2 <= n <= pc()["max_rounds"]:
        raise R.Stop(f"Retries are for rewrite rounds 2-{pc()['max_rounds']}")
    if write_row(n, target):
        raise R.Stop(f"{target} already has a round-{n} write")
    s = states(limit=n - 1).get(target)
    if not s or s["round"] != n - 1 or not s["checked"] or not failing(s["slots"]):
        raise R.Stop(f"{target}: round {n - 1} is not the last checked round with failing slots")
    manifest = R.rows(write_folder(n) / "manifest.jsonl")
    if not manifest:
        raise R.Stop(f"Round {n} has not run; use `write {n}`")
    main_ids = manifest[0]["items"]
    used = sum(r["id"] == f"{target}-r{n}" for r in R.rows(write_folder(n) / "errors.jsonl"))
    if f"{target}-r{n}" in main_ids and used < 3:
        raise R.Stop(f"{target}-r{n} still has attempts in the round's own folder; use `write {n}`")
    m = next_retry(n, target, "write")
    cap = main_cap(cap_usd)
    item = rewrite_item(target, n, s["slots"], base_items()[target])
    P.load_key()
    return R.execute(study(), retry_settings(n, target, m, "write"), [item], P.build, keep_rejected_text(P.check),
                     stage="canary", yes=yes, cap=cap, client=client)


def author_rewrite(target: str, cap_usd: float | None, yes: bool, client=None) -> dict:
    F.assert_frozen(fc())
    s = states().get(target)
    if not s or not s["checked"]:
        raise R.Stop(f"{target}: its last round is not checked")
    fail = failing(s["slots"])
    if not fail or any(s["slots"][i - 1].get("author_read") != "fail" for i in fail):
        raise R.Stop(f"{target}: an author rewrite needs failing slots that are all the author's fails, got {fail}")
    n = s["round"] + 1
    if write_row(n, target):
        raise R.Stop(f"{target} already has a round-{n} write")
    m = next_retry(n, target, "write")
    cap = main_cap(cap_usd)
    item = rewrite_item(target, n, s["slots"], base_items()[target])
    P.load_key()
    return R.execute(study(), retry_settings(n, target, m, "write"), [item], P.build, keep_rejected_text(P.check),
                     stage="canary", yes=yes, cap=cap, client=client)


def retry_check(n: int, target: str, cap_usd: float | None, yes: bool, client=None) -> dict:
    F.assert_frozen(fc())
    row = write_row(n, target)
    if not row:
        raise R.Stop(f"{target} has no round-{n} write to check")
    if round_verdicts(n, target) is not None:
        raise R.Stop(f"{target}-r{n} is already checked")
    m = next_retry(n, target, "check")
    cap = main_cap(cap_usd)
    b = base_items()[target]
    item = F.item(target, b["docket"], b["seed_id"], row["answer"]["copies"], f"round {n} write (retry)",
                  row["prompt_version"], f"{target}-r{n}")
    P.load_key()
    return R.execute(study(), retry_settings(n, target, m, "check"), [item], F.build, F.check, stage="canary",
                     yes=yes, cap=cap, client=client)


# --- free commands --------------------------------------------------------------------------------

def status() -> dict:
    out = {}
    for target, s in states().items():
        out[target] = {"round": s["round"], "checked": s["checked"], "failing": failing(s["slots"]) if s["slots"] else None}
    return out


def assemble() -> list[Path]:
    st, base = states(), base_items()
    dest = P.OUT / "final"
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for target, s in st.items():
        if not s["round"] or not s["checked"]:
            raise R.Stop(f"{target}: not written and checked yet")
        if failing(s["slots"]) and s["round"] < pc()["max_rounds"]:
            raise R.Stop(f"{target}: slots {failing(s['slots'])} still fail and round {s['round'] + 1} is allowed")
    for target, s in st.items():
        b = base[target]
        path = dest / f"{target}.json"
        if path.exists():
            raise R.Stop(f"{path} exists; final sets are not overwritten")
        path.write_text(json.dumps({
            "target": target, "docket": b["docket"], "position": b["position"], "seed_id": b["seed_id"],
            "made_by": pc()["model"]["model_id"], "checked_by": fc()["model"]["model_id"] + " (checker-v2, frozen)",
            "made_by_note": ("AI-made paraphrased copies. Each passed the frozen AI checker, or the checker failed it and "
                             "the author passed it on reading (author: pass; AI-assisted judgment); `edited` marks an "
                             "edit by a model that the author approved; `unresolved` marks a copy still failing"),
            "copies": [{"slot": x["slot"], "text": x["text"], "round": x["round"], "checker": x["checker"],
                        "author": x.get("author_read") or x.get("author"), "edited": x.get("edited"),
                        "unresolved": x["fail"] or None} for x in s["slots"]],
            "unresolved": failing(s["slots"]), "assembled_at": datetime.now(timezone.utc).isoformat(),
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


def g2_sample(n: int | None = None) -> Path:
    n = n or pc()["g2_sample"]
    seen = author_read_texts()
    read_shas = {a["text_sha256"] for a in unresolved_reads()} | {F.sha(e["text"]) for e in approved_edits()}
    pool = []
    for path in sorted((P.OUT / "final").glob("T*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        pool += [(d["target"], c["slot"], c["text"]) for c in d["copies"]
                 if c["text"] and not c["unresolved"] and P.normalized(c["text"]) not in seen
                 and F.sha(c["text"]) not in read_shas]
    if len(pool) < n:
        raise R.Stop(f"Only {len(pool)} unread final copies")
    pick = sorted(random.Random("g2-author-read").sample(pool, n))
    out = F.run_dir() / "g2-read.json"
    if out.exists():
        raise R.Stop(f"{out} exists; the G2 sample is drawn once")
    out.write_text(json.dumps({"seed": "g2-author-read", "pool": len(pool), "drawn_at": datetime.now(timezone.utc).isoformat(),
                               "copies": [{"target": t, "slot": s} for t, s, _ in pick]}, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Step 04 main run: write, check, rewrite, assemble.")
    ap.add_argument("command", choices=["status", "samples", "write", "check", "retry-write", "retry-check", "author-rewrite",
                                            "assemble", "g2-sample"])
    ap.add_argument("round", nargs="?", type=int)
    ap.add_argument("target", nargs="?")
    ap.add_argument("--target", dest="target_opt")
    ap.add_argument("--main-cap", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--simulate-crash-after", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.command == "status":
            print(json.dumps(status(), indent=1))
        elif a.command == "samples":
            items = write_items(a.round)
            Path(a.out).write_text("".join(json.dumps(P.build(it), ensure_ascii=True) + "\n" for it in items[:2]),
                                   encoding="utf-8")
            print(f"wrote {min(2, len(items))} of {len(items)} round-{a.round} request bodies to {a.out}")
        elif a.command == "write":
            print(json.dumps(write(a.round, a.main_cap, a.yes, a.simulate_crash_after), indent=1))
        elif a.command == "check":
            print(json.dumps(check(a.round, a.main_cap, a.yes, a.simulate_crash_after), indent=1))
        elif a.command == "retry-write":
            print(json.dumps(retry_write(a.round, a.target, a.main_cap, a.yes), indent=1))
        elif a.command == "retry-check":
            print(json.dumps(retry_check(a.round, a.target, a.main_cap, a.yes), indent=1))
        elif a.command == "author-rewrite":
            print(json.dumps(author_rewrite(a.target_opt, a.main_cap, a.yes), indent=1))
        elif a.command == "assemble":
            print("\n".join(str(p) for p in assemble()))
        else:
            print(g2_sample())
    except R.Stop as exc:
        print(f"STOPPED: {exc} Nothing further was sent.", file=sys.stderr)
        return 2
    return 0
