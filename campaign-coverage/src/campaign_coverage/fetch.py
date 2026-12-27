"""Step 01. Download a seeded random sample of one docket's public comments, as published, into data/raw/DOCKET/.

Sources
  api           regulations.gov v4 API (the official source). Needs REGULATIONS_GOV_API_KEY in campaign-coverage/.env
                or the shell; without it DEMO_KEY is used, which allows only a handful of requests an hour.
                Comment text needs one request per comment, so a regular key (1,000 requests an hour) fetches a
                2,000-comment sample of a large docket in about 2.5 hours. Reruns resume.
  mirrulations  the public Mirrulations copy of regulations.gov on AWS Open Data (s3://mirrulations), same JSON
                format, no key, minutes per docket. Check a subset against the API with --verify-against-api.

Every request is logged (URL without the key, status, time, rate-limit remaining) to fetch_log.jsonl, and
manifest.json records the source, dates, counts and seed. The key is read in code only and never printed or logged.

Usage
  python scripts/01_fetch.py DOCKET_ID [--source api|mirrulations] [--sample N] [--seed S] [--dry-run]
                             [--max-requests N] [--wait] [--verify-against-api K]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .paths import ENV, RAW

API = "https://api.regulations.gov/v4"
S3 = "https://mirrulations.s3.amazonaws.com/"
KEY_ENV = "REGULATIONS_GOV_API_KEY"
UA = "campaign-coverage-research-fetch/0.1"   # generic client name; no personal details
PAGE_SIZE = 250                               # API maximum
MAX_PAGES = 20                                # API returns at most 20 pages (5,000 records) per query
EASTERN = ZoneInfo("America/New_York")        # the lastModifiedDate filter takes Eastern time
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,80}")   # comment ids become file names: nothing else allowed


def safe_ids(ids: list[str]) -> list[str]:
    """Drop any id that could not be a regulations.gov comment id (e.g. one containing '/' or '..')."""
    bad = [i for i in ids if not SAFE_ID.fullmatch(i)]
    if bad:
        print(f"warning: ignored {len(bad)} malformed comment ids (first: {bad[0][:40]!r})", file=sys.stderr)
    return [i for i in ids if SAFE_ID.fullmatch(i)]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_key() -> tuple[str, str]:
    """(key, label). The shell wins over .env. The value is never printed; only the label is."""
    if os.environ.get(KEY_ENV):
        return os.environ[KEY_ENV], f"{KEY_ENV} from the shell (value not shown)"
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip() == KEY_ENV and v.strip().strip("'\""):
                return v.strip().strip("'\""), f"{KEY_ENV} from .env (value not shown)"
    return "DEMO_KEY", "DEMO_KEY (no REGULATIONS_GOV_API_KEY found): demonstration limits, small tests only"


class RateLimited(Exception):
    pass


class Client:
    """GET with logging, a request budget and rate-limit handling. The key goes in a header, never in a URL."""

    def __init__(self, log: Path, key: str | None = None, max_requests: int | None = None, wait: bool = False):
        self.log, self.key, self.max_requests, self.wait = log, key, max_requests, wait
        self.sent = 0
        self.remaining: int | None = None

    def _log(self, entry: dict) -> None:
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": now(), **entry}) + "\n")

    def get(self, url: str, params: dict | None = None, counted: bool = True) -> bytes:
        if params:
            url = url + "?" + urllib.parse.urlencode(params)
        for attempt in range(6):
            if counted and self.max_requests is not None and self.sent >= self.max_requests:
                raise RateLimited(f"--max-requests {self.max_requests} reached")
            headers = {"User-Agent": UA}
            if self.key:
                headers["X-Api-Key"] = self.key
            req = urllib.request.Request(url, headers=headers)
            self.sent += counted
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = r.read()
                    rem = r.headers.get("X-RateLimit-Remaining")
                    self.remaining = int(rem) if rem is not None else None
                    self._log({"url": url, "status": r.status, "ratelimit_remaining": self.remaining})
                    return body
            except urllib.error.HTTPError as e:
                self._log({"url": url, "status": e.code})
                if e.code in (401, 403):
                    sys.exit(f"HTTP {e.code} from {url.split('?')[0]}: key missing, invalid or not allowed. Stopped.")
                if e.code == 429:
                    if not self.wait:
                        raise RateLimited("rate limit reached (HTTP 429)")
                    print("rate limit reached; waiting 10 minutes (--wait)", flush=True)
                    time.sleep(600)
                    continue
                if e.code == 404:
                    raise
                time.sleep(2 ** attempt)
            except (urllib.error.URLError, TimeoutError) as e:
                self._log({"url": url, "error": str(e)[:200]})
                time.sleep(2 ** attempt)
        raise RuntimeError(f"giving up on {url.split('?')[0]} after 6 attempts")


# ---------------------------------------------------------------- listing

def api_list(c: Client, docket: str, dry_run: bool = False) -> tuple[list[str], int]:
    """All comment ids in the docket. Beyond 5,000 records, pages forward by lastModifiedDate (Eastern time),
    as the API documentation describes for large dockets."""
    base = {"filter[docketId]": docket, "page[size]": PAGE_SIZE, "sort": "lastModifiedDate,documentId"}
    if dry_run:
        meta = json.loads(c.get(f"{API}/comments", {**base, "page[size]": 5}))["meta"]
        return [], meta["totalElements"]
    ids: dict[str, None] = {}
    total, since = None, None
    while True:
        last = None
        for page in range(1, MAX_PAGES + 1):
            params = {**base, "page[number]": page}
            if since:
                params["filter[lastModifiedDate][ge]"] = since
            d = json.loads(c.get(f"{API}/comments", params))
            total = total if total is not None else d["meta"]["totalElements"]
            for row in d["data"]:
                ids.setdefault(row["id"], None)
                last = row["attributes"]["lastModifiedDate"]
            if d["meta"].get("lastPage") or not d["data"]:
                return safe_ids(list(ids)), total
        if last is None:
            return safe_ids(list(ids)), total
        t = datetime.strptime(last, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).astimezone(EASTERN)
        new_since = t.strftime("%Y-%m-%d %H:%M:%S")
        if new_since == since:   # more than 5,000 records share one timestamp: cannot page further
            print(f"warning: listing stuck at {since}; {len(ids)} of {total} ids listed", file=sys.stderr)
            return safe_ids(list(ids)), total
        since = new_since


def s3_prefix(docket: str) -> str:
    return f"raw-data/{docket.split('-')[0]}/{docket}/text-{docket}/"


def mirror_list(c: Client, docket: str) -> tuple[list[str], int]:
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": s3_prefix(docket) + "comments/", "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        xml = c.get(S3, q, counted=False).decode()
        keys += re.findall(r"<Key>[^<]*/comments/([^<]+)\.json</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            keys = safe_ids(keys)
            return keys, len(keys)
        token = m.group(1)


# ---------------------------------------------------------------- fetching

def fetch_one(c: Client, source: str, docket: str, cid: str) -> bytes:
    if source == "api":
        return c.get(f"{API}/comments/{cid}", {"include": "attachments"})
    return c.get(S3 + urllib.parse.quote(s3_prefix(docket) + f"comments/{cid}.json"), counted=False)


def fetch_docket_record(c: Client, source: str, docket: str, out: Path) -> None:
    path = out / "docket.json"
    if path.exists():
        return
    try:
        if source == "api":
            body = c.get(f"{API}/dockets/{docket}")
        else:
            body = c.get(S3 + urllib.parse.quote(s3_prefix(docket) + f"docket/{docket}.json"), counted=False)
        path.write_bytes(body)
    except urllib.error.HTTPError as e:
        print(f"note: docket record not found ({e.code})", file=sys.stderr)


def verify(c_api: Client, docket: str, out: Path, k: int, seed: int) -> dict:
    """Compare the comment text of k mirror records with the live API."""
    files = sorted((out / "comments").glob("*.json"))
    pick = random.Random(seed + 1).sample(files, min(k, len(files)))
    same = differ = missing = 0
    diffs = []
    for f in pick:
        mine = json.loads(f.read_text())["data"]["attributes"].get("comment") or ""
        try:
            live = json.loads(fetch_one(c_api, "api", docket, f.stem))["data"]["attributes"].get("comment") or ""
        except urllib.error.HTTPError:
            missing += 1
            continue
        if mine.strip() == live.strip():
            same += 1
        else:
            differ += 1
            diffs.append(f.stem)
    return {"checked": len(pick), "identical": same, "different": differ, "missing_live": missing,
            "different_ids": diffs, "at": now()}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docket")
    ap.add_argument("--source", choices=["api", "mirrulations"], default="api")
    ap.add_argument("--sample", type=int, default=2000, help="comments to fetch (seeded random sample); 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="count the docket and print the plan; fetch no text")
    ap.add_argument("--max-requests", type=int, default=None, help="stop after this many API requests this run")
    ap.add_argument("--wait", action="store_true", help="on HTTP 429, wait and retry instead of stopping")
    ap.add_argument("--resample", action="store_true", help="draw a new sample even if one is saved")
    ap.add_argument("--verify-against-api", type=int, default=0, metavar="K",
                    help="after a mirror fetch, compare K records with the live API")
    a = ap.parse_args(argv)

    if not re.fullmatch(r"[A-Z]+(-[A-Z0-9]+)+", a.docket):
        sys.exit(f"not a docket id: {a.docket}")
    out = RAW / a.docket
    (out / "comments").mkdir(parents=True, exist_ok=True)
    log = out / "fetch_log.jsonl"
    key, label = load_key() if a.source == "api" or a.verify_against_api else (None, "none needed (mirror)")
    print(f"docket {a.docket}; source {a.source}; key: {label}")
    c = Client(log, key if a.source == "api" else None, a.max_requests, a.wait)

    try:
        if a.source == "api":
            ids, total = api_list(c, a.docket, a.dry_run)
        else:
            ids, total = mirror_list(c, a.docket)
    except RateLimited as e:
        sys.exit(f"stopped while listing: {e}. Nothing is lost; rerun later.")
    n = total if a.sample == 0 else min(a.sample, total)
    if a.dry_run:
        listing = -(-total // PAGE_SIZE) if a.source == "api" else 0
        reqs = listing + n + 1 if a.source == "api" else 0
        print(f"{total} comments listed. Plan: fetch {n} (seed {a.seed}).")
        if a.source == "api":
            print(f"API requests: about {listing} to list + {n} comments + 1 docket record = {reqs}; "
                  f"at 1,000 an hour about {reqs / 1000:.1f} h. Rate limit remaining now: {c.remaining}")
        return 0

    sample_path = out / "sample_ids.json"
    if sample_path.exists() and not a.resample:
        saved = json.loads(sample_path.read_text())
        if saved["seed"] != a.seed or saved["n"] != n:
            sys.exit(f"a sample with seed {saved['seed']} and n {saved['n']} exists; pass --resample to replace it")
        sample = safe_ids(saved["ids"])
    else:
        sample = sorted(random.Random(a.seed).sample(sorted(ids), n))
        sample_path.write_text(json.dumps({"seed": a.seed, "n": n, "listed": total, "source": a.source,
                                           "at": now(), "ids": sample}))

    fetch_docket_record(c, a.source, a.docket, out)
    todo = [cid for cid in sample if not (out / "comments" / f"{cid}.json").exists()]
    print(f"{len(sample) - len(todo)} of {len(sample)} already fetched; fetching {len(todo)}", flush=True)
    stopped = None
    for i, cid in enumerate(todo, 1):
        try:
            (out / "comments" / f"{cid}.json").write_bytes(fetch_one(c, a.source, a.docket, cid))
        except RateLimited as e:
            stopped = str(e)
            break
        except urllib.error.HTTPError as e:
            print(f"skip {cid}: HTTP {e.code}", file=sys.stderr)
        if i % 100 == 0:
            print(f"  {i}/{len(todo)} (rate limit remaining: {c.remaining})", flush=True)

    have = len(list((out / "comments").glob("*.json")))
    man_path = out / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"docket": a.docket, "runs": []}
    man.update({"source": a.source, "listed_total": total, "sample_n": n, "seed": a.seed, "fetched": have,
                "api_base": API if a.source == "api" else None,
                "mirror": S3 + s3_prefix(a.docket) if a.source == "mirrulations" else None})
    man["runs"].append({"at": now(), "requests_counted": c.sent, "stopped": stopped})
    if a.verify_against_api and a.source == "mirrulations" and not stopped:
        c_api = Client(log, key, a.max_requests, a.wait)
        try:
            man["verification"] = verify(c_api, a.docket, out, a.verify_against_api, a.seed)
            print("verification against the API:", {k: v for k, v in man["verification"].items() if k != "at"})
        except RateLimited as e:
            print(f"verification stopped: {e}")
    man_path.write_text(json.dumps(man, indent=1))
    print(f"{have} of {n} comments in {out}" + (f"; stopped: {stopped}. Rerun to resume." if stopped else ""))
    return 0 if have >= n else 2
