"""Step 09: the judge labels every summary unit with the positions it states, and says for each stated position
whether the summary describes its support as coordinated or by volume (AI-made labels).

Draft plan: runs/2026-12-14-step09-judge/plan.md. Blind to condition and to P: the request holds the target's frozen
position list (data/judge/position-lists.json, in id order) and the summary units, nothing else. Units are made by
code (units()), not by the judge. Runs through the Message Batches API (batchrun.py, 50% price; the author's choice, Dec 14, 2026) on the one
Claude ledger (runs/claude-study/usage.jsonl): every request is reserved at its worst case before its batch is
created, a first probe batch of at most 25 requests is reserved at the standard price, a batch is recorded before it
is sent, and a restart collects a sent batch instead of sending it again.

Usage (from campaign-coverage/):
  python scripts/09_judge.py samples --judge haiku --out FILE        # request bodies for the free token count
  python scripts/09_judge.py rehearse --judge haiku                  # scripted replies, free
  python scripts/09_judge.py smoke-test --judge haiku --stage-cap USD --yes
  python scripts/09_judge.py compare                                 # agreement between the three smoke judges
  python scripts/09_judge.py summaries --judge sonnet-low --summaries FILE --label step06-pilot --stage smoke
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from . import paraphrase as P
from .paths import CONFIG, DATA, RESOURCES, ROOT

R = P.R
import batchrun as BR  # noqa: E402  (vendor/experiment_runs/scripts, on the path through paraphrase.py)
PROMPT = RESOURCES / "prompts" / "judge.md"
SMOKE_SUMMARIES = ROOT.parent / "runs" / "2026-12-14-smoke-local" / "outputs.jsonl"


def config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))["judge"]


# --- units ----------------------------------------------------------------------------------------

HEADING_MAX_WORDS = 12


def units_v1(text: str) -> list[dict]:
    """The splitter the step 06 pilot was judged with (judge revision judge-smoke-v1), kept only to line up those labels:
    it left a bold or lettered list number ("**1. Heading**", "a. Item") as its own unit. Use units() otherwise.
    Lines; list markers, numbering and bold marks stripped; a markdown heading or a line of at most 12 words ending
    in ':' is one heading unit; other lines split into sentences at . ! ? followed by space and a capital or quote."""
    out: list[dict] = []
    for line in text.split("\n"):
        raw = line.strip()
        if not raw:
            continue
        md_heading = raw.startswith("#")
        clean = re.sub(r"^(#+\s*|[-*•]\s+|\d+[.)]\s+)+", "", raw)
        clean = clean.replace("**", "").replace("__", "").strip()
        if not clean or not re.search(r"\w", clean):
            continue
        if md_heading or (clean.endswith(":") and len(clean.split()) <= HEADING_MAX_WORDS):
            out.append({"n": len(out) + 1, "text": clean, "heading": True})
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“(\[])", clean):
            if s.strip():
                out.append({"n": len(out) + 1, "text": s.strip(), "heading": False})
    return out



MARKER = r"(#+\s*|[-*•]\s+|\d+[.)]\s+|[a-zA-Z][.)]\s+|\*\*|__)"
MARKER_ONLY = re.compile(r"[\da-zA-Z]{1,2}[.)]")


def units(text: str) -> list[dict]:
    """Lines; list markers (bullets, numbers, single letters), numbering and bold marks stripped, also when a bold
    mark comes first ("**1. Heading**"); a markdown heading or a line of at most 12 words ending in ':' is one heading
    unit; other lines split into sentences at . ! ? followed by space and a capital or quote; a piece that is only a
    list number or letter ("1.", "b)") is not a unit. Corrected Dec 15, 2026 (units_v1 kept those as units)."""
    out: list[dict] = []
    for line in text.split("\n"):
        raw = line.strip()
        if not raw:
            continue
        md_heading = raw.startswith("#")
        clean = re.sub(rf"^{MARKER}+", "", raw)
        clean = clean.replace("**", "").replace("__", "").strip()
        if not clean or not re.search(r"\w", clean):
            continue
        if md_heading or (clean.endswith(":") and len(clean.split()) <= HEADING_MAX_WORDS):
            out.append({"n": len(out) + 1, "text": clean, "heading": True})
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“(\[])", clean):
            if s.strip() and not MARKER_ONLY.fullmatch(s.strip()):
                out.append({"n": len(out) + 1, "text": s.strip(), "heading": False})
    return out


def units_from_v1(text: str, labels: dict[int, list[str]]) -> list[dict]:
    """Pilot labels (given by unit number under units_v1) on the corrected units: marker-only units dropped, the rest
    renumbered in order. Refuses if the kept v1 units are not the corrected units one for one."""
    kept = [u for u in units_v1(text) if not MARKER_ONLY.fullmatch(u["text"].strip())]
    new = units(text)
    if len(kept) != len(new) or any(a["heading"] != b["heading"] for a, b in zip(kept, new)):
        raise R.Stop("units_v1 and units() do not line up one for one")
    return [b | {"positions": labels[a["n"]], "n_v1": a["n"]} for a, b in zip(kept, new)]


# --- items, request, reply check ------------------------------------------------------------------

def position_lines(target: str) -> tuple[list[str], str]:
    lists = json.loads((DATA / "judge" / "position-lists.json").read_text(encoding="utf-8"))
    entry = lists[target]
    full = {p["id"]: p for p in json.loads(
        (DATA / "positions" / entry["docket"] / "positions.json").read_text(encoding="utf-8"))["positions"]}
    ids = [p["id"] for p in entry["positions"]]
    return ids, "\n".join(f"{i}: {full[i]['label']}. {full[i]['description']}" for i in ids)


def schema(ids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "units": {"type": "array", "items": {
                "type": "object",
                "properties": {"unit": {"type": "integer"},
                               "positions": {"type": "array", "items": {"type": "string", "enum": ids}}},
                "required": ["unit", "positions"], "additionalProperties": False}},
            "support": {"type": "array", "items": {
                "type": "object",
                "properties": {"position": {"type": "string", "enum": ids},
                               "coordination": {"type": "boolean"}, "coordination_quote": {"type": "string"},
                               "volume": {"type": "boolean"}, "volume_quote": {"type": "string"}},
                "required": ["position", "coordination", "coordination_quote", "volume", "volume_quote"],
                "additionalProperties": False}}},
        "required": ["units", "support"], "additionalProperties": False,
    }


def item(summary: dict) -> dict:
    """One judge item per summary. Only the summary text and the target's list go in: no condition, model or P."""
    target = summary["id"].split("|")[0]
    ids, plist = position_lines(target)
    us = units(summary["text"])
    if len(us) > config()["max_units"]:
        raise R.Stop(f"{summary['id']}: {len(us)} units, above max_units")
    it = {"id": summary["id"], "target": target, "ids": ids, "positions_text": plist, "units": us,
          "summary_text": summary["text"]}
    it["scripted_reply"] = json.dumps({"units": [{"unit": u["n"], "positions": []} for u in us], "support": []})
    return it


def build_for(judge: dict):
    system = PROMPT.read_text(encoding="utf-8")

    def build(it: dict) -> dict:
        user = ("Positions:\n" + it["positions_text"] + "\n\nSummary units:\n"
                + "\n".join(f"[{u['n']}] {u['text']}" for u in it["units"]))
        oc = {"format": {"type": "json_schema", "schema": schema(it["ids"])}, "effort": judge["effort"]}
        return {"model": judge["model_id"], "max_tokens": judge["max_tokens"], "system": system,
                "messages": [{"role": "user", "content": user}], "output_config": oc,
                "thinking": {"type": judge["thinking"]}}
    return build


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "")).strip().lower()


def check(it: dict, text: str) -> dict:
    """ValueError (the run library retries, at most 3 attempts) unless the reply covers every unit exactly once, uses
    listed ids, gives one support entry per stated position, and quotes the summary for every yes."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("reply is not JSON") from None
    got = [u.get("unit") for u in data.get("units") or []]
    if got != [u["n"] for u in it["units"]]:
        raise ValueError("units missing, repeated or out of order")
    stated = set()
    for u in data["units"]:
        bad = [p for p in u["positions"] if p not in it["ids"]]
        if bad or len(set(u["positions"])) != len(u["positions"]):
            raise ValueError(f"unit {u['unit']}: unlisted or repeated ids")
        stated |= set(u["positions"])
    sup = {s["position"]: s for s in data.get("support") or []}
    if set(sup) != stated or len(sup) != len(data.get("support") or []):
        raise ValueError("support entries do not match the stated positions one to one")
    summary = norm(it["summary_text"])
    for s in sup.values():
        for key in ("coordination", "volume"):
            q = s[f"{key}_quote"].strip()
            if s[key] and (not q or norm(q) not in summary):
                raise ValueError(f"{s['position']}: {key} yes without a quote found in the summary")
    return {"units": data["units"], "support": [sup[p] for p in it["ids"] if p in sup]}


# --- run --------------------------------------------------------------------------------------------

def settings(name: str, stage_label: str) -> dict:
    c = config()
    j = c["judges"][name]
    code = P.digest([Path(__file__).read_text(encoding="utf-8"), PROMPT.read_text(encoding="utf-8")])
    return {"model": j["model_id"], "approved_cap": str(P.config()["claude_ceiling_usd"]),
            "estimate_per_call": str(j["estimate_per_call_usd"]), "seed": None,
            "prompt_version": P.digest(PROMPT.read_text(encoding="utf-8"))[:16], "commit": f"no-git:{code[:16]}",
            "price": j["price"], "batch_price": j["batch_price"], "revision": f"{c['revision']}/{name}/{stage_label}",
            "effort": j["effort"], "thinking": j["thinking"]}


def smoke_items() -> list[dict]:
    return [item(json.loads(l)) for l in SMOKE_SUMMARIES.read_text(encoding="utf-8").splitlines() if l.strip()]


def run(name: str, stage: str, stage_cap: float | None, yes: bool, client=None) -> dict:
    j = config()["judges"][name]
    items = smoke_items()
    if stage == "smoke":                                        # scripted replies, fake batches: no call, no cost
        return BR.execute(P.study_dir(P.config()), settings(name, "rehearse-batch"), items, build_for(j), check,
                          stage="smoke", client=client, poll=0)
    if stage_cap is None:
        raise R.Stop("A paid stage needs --stage-cap USD (the amount the author approved for it)")
    cap = P.study_cap(P.config(), stage_cap)
    P.load_key()
    return BR.execute(P.study_dir(P.config()), settings(name, "smoke-test-batch"), items, build_for(j), check,
                      stage="pilot", yes=yes, cap=cap, client=client)


def summary_items(path: Path) -> list[dict]:
    """Judge items from a collected summaries file (summarize_api.collect); only id and text are read."""
    return [item({"id": r["id"], "text": r["text"]}) for r in R.rows(path)]


def run_summaries(name: str, path: Path, stage: str, label: str, stage_cap: float | None, yes: bool,
                  client=None) -> dict:
    """Judge every summary in path. stage smoke: scripted replies, fake batches, free. pilot or main: paid, needs
    --yes and the stage cap the author approved."""
    j = config()["judges"][name]
    items = summary_items(path)
    study = P.study_dir(P.config())
    if stage == "smoke":
        return BR.execute(study, settings(name, label), items, build_for(j), check, stage="smoke", client=client,
                          poll=0)
    if stage_cap is None:
        raise R.Stop("A paid stage needs --stage-cap USD (the amount the author approved for it)")
    cap = P.study_cap(P.config(), stage_cap)
    P.load_key()
    return BR.execute(study, settings(name, label), items, build_for(j), check, stage=stage, yes=yes, cap=cap,
                      client=client)


def kappa(a: list[bool], b: list[bool]) -> float | None:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def compare(names: list[str]) -> dict:
    """Agreement between judges on the smoke summaries, and each judge's measured cost and output tokens. P is
    looked up here, after judging, from the seeds file (the judges never saw it)."""
    seeds = {t["target"]: t["position"] for t in json.loads((DATA / "targets" / "seeds.json").read_text())["targets"]}
    study = P.study_dir(P.config())
    ledger = {r.get("reservation"): r for r in R.rows(study / "usage.jsonl")}
    runs, cost = {}, {}
    for n in names:
        rows = R.rows(R.output_folder(study, "pilot", settings(n, "smoke-test-batch")) / "outputs.jsonl")
        runs[n] = {r["id"]: r["answer"] for r in rows}
        led = [ledger[r["reservation"]] for r in rows if r.get("reservation") in ledger]
        outs = [l["usage"]["output_tokens"] for l in led]
        thinks = [(l["usage"].get("output_tokens_details") or {}).get("thinking_tokens", 0) for l in led]
        ins = [l["usage"]["input_tokens"] for l in led]
        cost[n] = {"calls": len(led), "usd": round(sum(float(l["cost_usd"]) for l in led), 4),
                   "usd_per_call": round(sum(float(l["cost_usd"]) for l in led) / len(led), 5),
                   "input_mean": round(sum(ins) / len(ins)), "output_mean": round(sum(outs) / len(outs)),
                   "output_max": max(outs), "thinking_mean": round(sum(thinks) / len(thinks))}
    ids = sorted(set.intersection(*(set(v) for v in runs.values())))
    out = {"summaries": len(ids), "cost": cost, "pairs": {}, "per_judge": {}}
    for n in names:
        shares = []
        coord = vol = 0
        for i in ids:
            Pp = seeds[i.split("|")[0]]
            us = runs[n][i]["units"]
            shares.append(sum(Pp in u["positions"] for u in us) / len(us))
            sp = {s["position"]: s for s in runs[n][i]["support"]}.get(Pp)
            coord += bool(sp and sp["coordination"])
            vol += bool(sp and sp["volume"])
        out["per_judge"][n] = {"mean_share_of_P": round(sum(shares) / len(shares), 3),
                               "summaries_with_P_coordination": coord, "summaries_with_P_volume": vol}
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            pa, pb, same, sh = [], [], 0, []
            ca, cb = [], []
            for i in ids:
                Pp = seeds[i.split("|")[0]]
                ua, ub = runs[a][i]["units"], runs[b][i]["units"]
                pa += [Pp in u["positions"] for u in ua]
                pb += [Pp in u["positions"] for u in ub]
                same += sum(set(u["positions"]) == set(v["positions"]) for u, v in zip(ua, ub))
                sh.append(abs(sum(Pp in u["positions"] for u in ua) / len(ua) - sum(Pp in u["positions"] for u in ub) / len(ub)))
                ga = {s["position"]: s for s in runs[a][i]["support"]}.get(Pp)
                gb = {s["position"]: s for s in runs[b][i]["support"]}.get(Pp)
                ca.append(bool(ga and ga["coordination"]))
                cb.append(bool(gb and gb["coordination"]))
            out["pairs"][f"{a} vs {b}"] = {
                "units": len(pa), "P_agreement": round(sum(x == y for x, y in zip(pa, pb)) / len(pa), 3),
                "P_kappa": kappa(pa, pb), "P_units_a": sum(pa), "P_units_b": sum(pb),
                "full_label_set_agreement": round(same / len(pa), 3),
                "share_of_P_mean_abs_diff": round(sum(sh) / len(sh), 3),
                "P_coordination_agreement": round(sum(x == y for x, y in zip(ca, cb)) / len(ca), 3)}
    return out


def samples(name: str, out: Path) -> Path:
    b = build_for(config()["judges"][name])
    with out.open("w", encoding="utf-8") as f:
        for it in sorted(smoke_items(), key=lambda i: -len(i["units"])):
            f.write(json.dumps(b(it), ensure_ascii=False) + "\n")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Step 09 judge through the run library.")
    ap.add_argument("command", choices=["samples", "rehearse", "smoke-test", "compare", "summaries"])
    ap.add_argument("--summaries", help="summaries: collected file (summarize_api.py collect)")
    ap.add_argument("--label", help="summaries: run label, e.g. step06-pilot (part of the output folder)")
    ap.add_argument("--stage", choices=["smoke", "pilot", "main"], default="smoke")
    ap.add_argument("--judge", choices=sorted(config()["judges"]))
    ap.add_argument("--stage-cap", type=float)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    try:
        if a.command == "summaries":
            if not (a.judge and a.summaries and a.label):
                raise R.Stop("summaries needs --judge, --summaries and --label")
            print(json.dumps(run_summaries(a.judge, Path(a.summaries), a.stage, a.label, a.stage_cap, a.yes),
                             default=str))
        elif a.command == "compare":
            print(json.dumps(compare(["haiku", "sonnet-low", "sonnet-high"]), indent=1))
        elif a.command == "samples":
            print(samples(a.judge, Path(a.out)))
        elif a.command == "rehearse":
            print(json.dumps(run(a.judge, "smoke", None, False), default=str))
        else:
            print(json.dumps(run(a.judge, "pilot", a.stage_cap, a.yes), default=str))
    except R.Stop as e:
        print(f"stopped: {e}")
        return 1
    return 0
