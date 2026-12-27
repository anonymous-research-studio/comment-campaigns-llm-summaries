"""Rebuild every comment collection from comment IDs.

The package ships comment IDs, not comment text. This module fetches each listed comment from the public
Mirrulations copy of regulations.gov (no key needed) or from the regulations.gov v4 API, strips personal details
with the same rules as step 02 (clean.scrub), and assembles each collection in the order given by
data/ids/collections.json. Paraphrased copies come from data/paraphrases/final/<target>.json. Every rebuilt
collection is checked against the SHA-256 in the manifest, which is the hash of the exact list of texts the
summarizers read.

Output, in the format the summarize step reads:
  data/collections/<target>.json            base collections
  data/collections/addenda/<target>.json    PARAPHRASE at n = 10 for the two targets with 10 distinct commenters
Fetched comments are cached in data/raw/<docket>/comments/<id>.json, so a rerun reads the cache.

Usage (from campaign-coverage/):
  python scripts/00_rebuild_collections.py                 # Mirrulations copy, no key
  python scripts/00_rebuild_collections.py --source api    # regulations.gov API (REGULATIONS_GOV_API_KEY)
  python scripts/00_rebuild_collections.py --check-only    # verify existing data/collections against the manifest
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import clean, fetch
from .collections_build import digest
from .paths import DATA

MANIFEST = DATA / "ids" / "collections.json"
PARA = DATA / "paraphrases" / "final"
OUT = DATA / "collections"
CACHE = DATA / "raw"


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def raw_record(docket: str, cid: str, client: fetch.Client | None, source: str) -> dict:
    """The comment's published JSON record, from the cache or fetched once and cached."""
    path = CACHE / docket / "comments" / f"{cid}.json"
    if not path.exists():
        if client is None:
            raise SystemExit(f"{cid}: not in {path.parent} and fetching is off (--check-only)")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch.fetch_one(client, source, docket, cid))
    return json.loads(path.read_text(encoding="utf-8"))


def cleaned_text(record: dict) -> str:
    a = record["data"]["attributes"]
    text, _ = clean.scrub(clean.to_text(a.get("comment")), a.get("firstName"), a.get("lastName"))
    return text


def paraphrases(target: str, seed_id: str) -> dict[str, str]:
    p = json.loads((PARA / f"{target}.json").read_text(encoding="utf-8"))
    if p["seed_id"] != seed_id:
        raise SystemExit(f"{target}: paraphrase file is for seed {p['seed_id']}, manifest says {seed_id}")
    return {f"{target}-paraphrase-{c['slot']:02d}": c["text"] for c in p["copies"]}


def rebuild(client: fetch.Client | None, source: str) -> dict:
    man = manifest()
    report = {"targets": 0, "collections": 0, "mismatches": []}
    for target, t in man.items():
        para = paraphrases(target, t["seed_id"])
        texts: dict[str, str] = {}

        def text_of(src: str, cid: str) -> str:
            if src == "paraphrase":
                return para[cid]
            if cid not in texts:
                texts[cid] = cleaned_text(raw_record(t["docket"], cid, client, source))
            return texts[cid]

        base, add = {}, {}
        for name, c in t["collections"].items():
            items = [{"source": src, "id": cid, "text": text_of(src, cid)} for src, cid in c["items"]]
            built = {"n_comments": len(items), "words": sum(len(x["text"].split()) for x in items),
                     "sha256": digest(items), "items": items}
            if built["sha256"] != c["sha256"]:
                report["mismatches"].append(f"{target} {name}")
            (add if c.get("addendum") else base)[name] = built
            report["collections"] += 1
        head = {k: t[k] for k in ("target", "docket", "position", "seed_id", "layout", "n_distinct")}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{target}.json").write_text(json.dumps(head | {"collections": base}, indent=1,
                                                       ensure_ascii=False) + "\n", encoding="utf-8")
        if add:
            (OUT / "addenda").mkdir(parents=True, exist_ok=True)
            (OUT / "addenda" / f"{target}.json").write_text(
                json.dumps({"target": target, "docket": t["docket"], "collections": add}, indent=1,
                           ensure_ascii=False) + "\n", encoding="utf-8")
        report["targets"] += 1
    return report


def check() -> dict:
    """Compare data/collections (built or rebuilt) with the manifest, hash by hash."""
    man = manifest()
    out = {"collections": 0, "mismatches": []}
    for target, t in man.items():
        stored = json.loads((OUT / f"{target}.json").read_text(encoding="utf-8"))["collections"]
        add = OUT / "addenda" / f"{target}.json"
        if add.exists():
            stored |= json.loads(add.read_text(encoding="utf-8"))["collections"]
        for name, c in t["collections"].items():
            out["collections"] += 1
            if name not in stored or digest(stored[name]["items"]) != c["sha256"]:
                out["mismatches"].append(f"{target} {name}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=["mirrulations", "api"], default="mirrulations")
    ap.add_argument("--check-only", action="store_true", help="only compare data/collections with the manifest")
    a = ap.parse_args(argv)
    if a.check_only:
        r = check()
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        key = fetch.load_key()[0] if a.source == "api" else None
        client = fetch.Client(CACHE / "rebuild_fetch_log.jsonl", key=key)
        r = rebuild(client, a.source)
    print(json.dumps(r, indent=1))
    if r["mismatches"]:
        print(f"{len(r['mismatches'])} collection(s) differ from the manifest", file=sys.stderr)
        return 1
    print(f"all {r['collections']} collections match the manifest")
    return 0
