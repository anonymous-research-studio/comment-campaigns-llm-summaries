"""Step 02. Strip personal details from downloaded comments, flag unusable ones, and cluster near-duplicates with
MinHash to find real form-letter campaigns. No model calls.

Reads data/raw/DOCKET/comments/*.json (step 01) and writes data/clean/DOCKET/:
  comments.jsonl  one row per comment: scrubbed text, flags, agency-reported duplicate count, cluster at the
                  campaign threshold, and distinct_ok (a singleton even at the looser threshold, so usable as a
                  DISTINCT supporter). No submitter fields are kept.
  clusters.json   every cluster of 2 or more at the campaign threshold, largest first, with a scrubbed excerpt.
  summary.json    counts, settings, redaction totals and cluster sizes at every sensitivity threshold.
  spotcheck.md    a seeded sample shown before and after scrubbing, for the author's check. LOCAL ONLY: the
                  "before" text holds personal details as published; never share or commit it.

Scrubbing is rule-based (see scrub()): e-mail addresses, phone numbers, street and PO box addresses,
"City, ST 12345" lines, the record's own firstName/lastName wherever they appear in the text, self-identifications
("my name is ...", "I, ..., am"), and the signature block after a closing ("Sincerely," ...). Names of officials in
salutations and organization names are kept. Rules miss some names: the spot-check exists for that.

Usage
  python scripts/02_clean.py DOCKET_ID [DOCKET_ID ...] [--spotcheck N]
  python scripts/02_clean.py --selftest
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .paths import CLEAN, CONFIG, RAW

DEFAULTS = {"shingle_words": 5, "num_perm": 128, "seed": 1, "threshold_campaign": 0.7, "threshold_distinct": 0.5,
            "sensitivity": [0.5, 0.7, 0.9], "min_words": 25, "attachment_max_words": 60}

# ---------------------------------------------------------------- text

def to_text(raw: str | None) -> str:
    s = raw or ""
    s = re.sub(r"(?i)<\s*br\s*/?>|</\s*(p|div|li|tr|h[1-6])\s*>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(html.unescape(s))          # some comments are entity-encoded twice (&amp;lpar;)
    s = s.replace("\u00a0", " ")
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in s.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def n_words(t: str) -> int:
    return len(re.findall(r"\w+", t))


ATTACH = re.compile(r"(?i)\b(see|please see|refer to|find)\b[^.\n]{0,40}\b(attach|enclos|upload|file)|"
                    r"\battached (is|are|please find|file|letter|comment|document)")

# ---------------------------------------------------------------- scrubbing

NAME_TOKEN = r"[A-Z][a-zA-Z'’\-]+"
STATES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|"
          "Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|"
          "Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|"
          "North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|"
          "Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming|District of Columbia|"
          "Puerto Rico")
PLACEHOLDER_IN = re.compile(r"\[(EMAIL|PHONE|ADDRESS|NAME|PLACE)\]")
PATTERNS = [
    ("email", re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+"), "[EMAIL]"),
    ("phone", re.compile(r"(?<!\w)(?:\+?1[\s.\-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?!\w)"), "[PHONE]"),
    ("address", re.compile(r"\b(?!(?:19|20)\d\d\s)\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][a-zA-Z]*\.?\s+){1,4}"
                           r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|"
                           r"Circle|Cir|Terrace|Ter|Highway|Hwy|Parkway|Pkwy|Trail|Trl)\b\.?"
                           r"(?:,?\s*(?:Apt|Apartment|Suite|Ste|Unit|#)\.?\s*[\w\-]+)?(?=\s*(?:[,.;\n]|$))"), "[ADDRESS]"),
    ("address", re.compile(r"(?i)\bP\.?\s?O\.?\s+Box\s+\d+"), "[ADDRESS]"),
    ("address", re.compile(rf"\b[A-Z][a-zA-Z .'\-]{{1,30}}\s*,\s*(?:{STATES}|[A-Z]{{2}})\.?\s+\d{{5}}(?:-\d{{4}})?\b"),
     "[ADDRESS]"),
]
STATE_CODES = ("AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|"
               "OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC|PR")
# "City, State" or "City, ST" without a ZIP code (author's decision, Dec 10, 2026): replaced by [PLACE]. The pair must
# end at punctuation, a line end or the text end, so "Unfortunately, Texas has" and "nurses, OR aides" are left alone,
# and a first word that is itself a state ("Texas, Florida, and Ohio") is not taken for a city.
_NOT_CITY = rf"(?!(?:{STATES}|In|At|From|To|Near|Of|And|The|My|Our|Here|There|Outside|Rural|Northern|Southern)\b)"
PLACE = re.compile(rf"\b{_NOT_CITY}[A-Z][a-z]+(?:[ \-.]{_NOT_CITY}[A-Z][a-z]+){{0,2}}\s*,\s*(?:{STATES}|(?:{STATE_CODES})\b)"
                   rf"(?=\s*(?:[,.;:!?)\n]|$))")
SELF_ID = [
    # "my name is jane doe" written in lowercase (the capitalized patterns below miss it); stops at "and", "i", "am"
    re.compile(r"\b((?i:my name is)\s+)((?!(?:not|irrelevant|unimportant|and|i|am|a|the)\b)[a-z][a-z'\-]+"
               r"(?:\s+(?!(?:and|i|am|a|the|from|of|in|at|with)\b)[a-z][a-z'\-]+){0,2})"),
    re.compile(rf"(?i:\b((?:my name is|my name's|i am called)\s+))({NAME_TOKEN}(?:\s+[A-Z](?:\.|\b))?(?:\s+{NAME_TOKEN}){{0,2}})"),
    re.compile(rf"(\bI,\s+)({NAME_TOKEN}(?:\s+[A-Z](?:\.|\b))?(?:\s+{NAME_TOKEN}){{0,2}})(?=,)"),
]
CLOSING = re.compile(r"(?i)(?:^|\n|[.!?]\s+)\s*(sincerely(?: yours)?|respectfully(?: submitted| yours)?|"
                     r"(?:best|kind|warm(?:est)?|with) regards|regards|yours truly|very truly yours|cordially|"
                     r"best wishes|thank you|thanks|with gratitude|best)(?:\s*[,.!:\-]+|[ \t]*(?=\n|$))")
TRAIL_NAME = re.compile(rf"\n\s*(?:[-–—]+\s*)?{NAME_TOKEN}(?:\s+(?:[A-Z]\.?|{NAME_TOKEN})){{0,3}}\s*$")
TRAIL_DASH = re.compile(rf"\s[-–—]{{1,2}}\s*{NAME_TOKEN}(?:\s+(?:[A-Z]\.?|{NAME_TOKEN})){{0,2}}\s*$")
NOT_NAMES = {"anonymous", "anon", "public", "citizen", "concerned", "none", "n/a", "na", "private", "individual",
             "comment", "comments", "mr", "mrs", "ms", "dr", "unknown", "x", "xx", "xxx"}
COMMON_WORDS = {"will", "hope", "grace", "faith", "joy", "mark", "bill", "rose", "may", "june", "april", "art",
                "dawn", "rich", "frank", "sue", "pat", "chase", "drew", "lane", "young", "white", "black", "brown",
                "green", "long", "best", "love", "king", "hill", "wood", "page", "rule", "law", "care", "price"}
SIGNATURE_MAX_WORDS = 40


def looks_like_signature(rest: str) -> bool:
    """Text after a closing is a signature block if it is short and mostly names, titles and places, not a sentence."""
    words = re.findall(r"[A-Za-z][\w'’.\-]*", rest)
    if not words or n_words(rest) > SIGNATURE_MAX_WORDS:
        return False
    lower = sum(1 for w in words if w[0].islower())
    return len(words) <= 8 or lower / len(words) <= 0.5


# The docket agencies' own mailing addresses (letterheads, "submitted to" lines) are public, not personal, and are
# kept (author's spot-check, Dec 10, 2026). Street addresses and ZIP codes used only by the agency are kept as they
# are; a ZIP code shared with homes nearby (22152 Springfield VA, 21244 Windsor Mill MD) is kept only when the agency
# is named in the 300 characters before it, so a writer living there is still removed.
AGENCY_STREETS = ("1900 e street", "7500 security", "8701 morrissette", "200 independence")
AGENCY_ZIP_ONLY = re.compile(r"\b(?:20415|20201|21244-(?:1850|8010|8016))\b")
AGENCY_ZIP_SHARED = re.compile(r"\b(?:22152|21244)\b")
AGENCY_NAMES = re.compile(r"(?i)office of personnel management|\bOPM\b|drug enforcement|\bDEA\b|centers for medicare|"
                          r"\bCMS\b|health and human services|\bHHS\b")


def is_agency_address(m: re.Match) -> bool:
    s = m.group(0)
    if s.lower().lstrip().startswith(AGENCY_STREETS) or AGENCY_ZIP_ONLY.search(s):
        return True
    return bool(AGENCY_ZIP_SHARED.search(s) and AGENCY_NAMES.search(m.string[max(0, m.start() - 300):m.start()]))


# A line inside a removed signature block is kept when every word is a role or status word ("Retired",
# "Veteran, Retired", "Retired RN"): it says who is writing without naming anyone. A line with any other word
# (an employer, a place, a name) goes with the block (author's decisions, Dec 10, 2026).
STATUS_WORDS = {
    "retired", "retiree", "former", "veteran", "veterans", "vet", "disabled", "combat", "military", "army", "navy",
    "marine", "marines", "usmc", "usn", "usaf", "air", "force", "coast", "guard", "national", "us", "u.s.",
    "nurse", "nurses", "rn", "lpn", "lvn", "cna", "np", "aprn", "dnp", "msn", "bsn", "md", "do", "pa", "pa-c", "phd",
    "pharmd", "rph", "physician", "doctor", "dr", "pharmacist", "practitioner", "registered", "licensed", "practical",
    "certified", "nursing", "assistant", "aide", "medical", "health", "care", "caregiver", "patient", "student",
    "parent", "mother", "father", "mom", "dad", "grandmother", "grandfather", "grandparent", "teacher", "attorney",
    "lawyer", "social", "worker", "counselor", "therapist", "psychologist", "psychiatrist", "administrator", "police",
    "officer", "firefighter", "emt", "paramedic", "citizen", "concerned", "taxpayer", "voter", "federal", "employee",
    "small", "business", "owner", "farmer", "future", "public", "servant", "civil", "service", "career",
    "and", "of", "the", "a", "an",
}


def status_lines(block: str) -> list[str]:
    keep = []
    for ln in block.split("\n"):
        ln = ln.strip()
        toks = re.findall(r"[A-Za-z][A-Za-z.\-]*", ln)
        if (toks and len(toks) <= 8 and not PLACEHOLDER_IN.search(ln)
                and all(t.lower().rstrip(".") in STATUS_WORDS or t.lower() in STATUS_WORDS for t in toks)
                and any(t.lower().rstrip(".") not in {"and", "of", "the", "a", "an"} for t in toks)):
            keep.append(ln)
    return keep


SIGNOFF_WORDS = {"best", "cheers", "peace", "blessings", "thanks", "regards", "love"}


def is_signoff_phrase(line: str) -> bool:
    """A closing line ending in a comma, with no placeholder and no capitalized word after the first except words
    in capitals for emphasis: "Urgently,", "One of your MANY concerned citizens,". Not "Your friend Sam,"."""
    ln = line.strip()
    if not ln.endswith(",") or PLACEHOLDER_IN.search(ln):
        return False
    toks = re.findall(r"[A-Za-z][A-Za-z'’]*", ln)
    if not toks:
        return False
    if all(t.lower().rstrip(".") in STATUS_WORDS for t in toks):   # "A Future Public Servant,"
        return any(t.lower() not in {"and", "of", "the", "a", "an"} for t in toks)
    if len(toks) == 1:
        return bool(re.fullmatch(r"[A-Z][a-z]+ly", toks[0])) or toks[0].lower() in SIGNOFF_WORDS
    rest = toks[1:]
    return any(t[0].islower() for t in rest) and all(t[0].islower() or t.isupper() for t in rest)


def trailing_block(text: str) -> tuple[str, str] | None:
    """Split off the final run of short lines with no sentence ending (a signature or address block). Returns
    (body, block) when the block holds a placeholder or directly follows a closing line, else None."""
    lines = text.rstrip().split("\n")
    block: list[str] = []
    while lines:
        ln = lines[-1].strip()
        if not ln:
            lines.pop()
            continue
        sentence_end = re.search(r"[.!?]\s*$", ln) and not re.search(r"\b[A-Z][a-z]?\.$", ln)
        if n_words(ln) > 8 or sentence_end:
            break
        block.insert(0, lines.pop())
    if not block or not lines or n_words(" ".join(block)) > SIGNATURE_MAX_WORDS:
        return None
    # a sign-off phrase that opens the block ("Urgently,", "One of your MANY concerned citizens,") is the
    # writer's words, not a signature: it stays in the body and only what follows it is removed
    while len(block) > 1 and is_signoff_phrase(block[0]):
        lines.append(block.pop(0))
    before = lines[-1].strip()
    after_closing = bool(CLOSING.fullmatch("\n" + before)) or bool(re.match(
        r"(?i)(sincerely|respectfully|regards|thank you|thanks|best)\b", before)) and n_words(before) <= 12
    if PLACEHOLDER_IN.search(" ".join(block)) or after_closing:
        return "\n".join(lines), "\n".join(block)
    return None


def scrub(text: str, first: str | None = None, last: str | None = None) -> tuple[str, Counter]:
    """Return the text with personal details replaced by [EMAIL], [PHONE], [ADDRESS], [NAME] or [SIGNATURE],
    and a count of each replacement."""
    n = Counter()
    for kind, pat, repl in PATTERNS:
        hits = [0]

        def sub(m, repl=repl, kind=kind, hits=hits):
            if kind == "address" and is_agency_address(m):
                return m.group(0)
            hits[0] += 1
            return repl
        text = pat.sub(sub, text)
        n[kind] += hits[0]
    text, k = PLACE.subn("[PLACE]", text)
    n["place"] += k
    first = (first or "").strip()
    last = (last or "").strip()
    if first.lower() in NOT_NAMES:
        first = ""
    if last.lower() in NOT_NAMES:
        last = ""
    if first and last:
        text, k = re.subn(rf"\b{re.escape(first)}\s+(?:[A-Z]\.?\s+)?{re.escape(last)}\b", "[NAME]", text,
                          flags=re.IGNORECASE)
        n["name"] += k
    for part in (last, first):
        if len(part) >= 3 and part.lower() not in COMMON_WORDS:
            # any case in the record ("JAMES", "james"), but only capitalized occurrences in the text, so an
            # ordinary word that is also a name ("would mark a step") is left alone
            hits = [0]

            def repl(m, hits=hits):
                if m.group(0)[0].isupper():
                    hits[0] += 1
                    return "[NAME]"
                return m.group(0)
            text = re.sub(rf"(?i)\b{re.escape(part)}\b", repl, text)
            n["name"] += hits[0]
    # a middle name the record does not hold, left between the first and last name ("[NAME] Ann [NAME]")
    text, k = re.subn(r"\[NAME\](?:\s+[A-Z][A-Za-z'-]*\.?){1,2}\s+\[NAME\]", "[NAME]", text)
    n["name"] += k
    for pat in SELF_ID:
        text, k = pat.subn(lambda m: m.group(1) + "[NAME]", text)
        n["self_id"] += k
    # signature: the last closing with at most SIGNATURE_MAX_WORDS words after it
    last_close = None
    for m in CLOSING.finditer(text):
        last_close = m
    if last_close and looks_like_signature(text[last_close.end():]):
        kept = status_lines(text[last_close.end():])
        text = text[:last_close.end()].rstrip() + "\n[SIGNATURE]" + "".join("\n" + k for k in kept)
        n["signature"] += 1
    elif (tb := trailing_block(text)) is not None:
        kept = status_lines(tb[1])
        text = tb[0].rstrip() + "\n[SIGNATURE]" + "".join("\n" + k for k in kept)
        n["signature"] += 1
    elif last_close is None or n_words(text[last_close.end():]) > 0:
        for pat in (TRAIL_NAME, TRAIL_DASH):
            m = pat.search(text)
            letters = re.findall(r"[A-Za-z]+", m.group(0)) if m else []
            if m and CLOSING.fullmatch("\n" + m.group(0).strip().lstrip("-–— ")):
                continue   # a bare closing ("Sincerely") with no name after it is the writer's words, not a name
            if (first or last) and len(letters) >= 2 and all(w.isupper() for w in letters):
                # the record names the writer and own-name removal ran first, so a remaining line in capitals
                # ("TRUST DOCTORS") is a slogan; without a name in the record it is still treated as a name
                continue
            new, k = pat.subn("\n[SIGNATURE]", text)
            if k and n_words(text) - n_words(new) <= 5:
                text = new
                n["signature"] += 1
                break
    # the writer's own name in lowercase ("helen!" just before the signature; "I Rose baena"). Only in two name
    # positions, so a surname that is also a word ("means", "day") is left alone elsewhere
    for part in (last, first):
        if len(part) >= 3 and part.lower() not in COMMON_WORDS:
            low = re.escape(part.lower())
            text, k1 = re.subn(rf"\b{low}\b(?=[\s!.,]*(?:\n\[SIGNATURE\]|$))", "[NAME]", text)
            text, k2 = re.subn(rf"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+\s+{low}\b", "[NAME]", text)
            n["name"] += k1 + k2
    return text, +n


# ---------------------------------------------------------------- MinHash clustering

PLACEHOLDER = re.compile(r"\[(EMAIL|PHONE|ADDRESS|NAME|PLACE|SIGNATURE)\]")


def shingles(text: str, k: int) -> set[bytes]:
    w = re.findall(r"[a-z0-9']+", PLACEHOLDER.sub(" ", text).lower())
    if len(w) < k:
        return {" ".join(w).encode()} if w else set()
    return {" ".join(w[i:i + k]).encode() for i in range(len(w) - k + 1)}


def cluster(sigs: dict, threshold: float, num_perm: int) -> dict[str, str]:
    """Connected components of pairs whose estimated Jaccard is at least threshold (LSH candidates, then checked)."""
    from datasketch import MinHashLSH
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for cid, m in sigs.items():
        lsh.insert(cid, m)
    parent = {cid: cid for cid in sigs}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for cid, m in sigs.items():
        for other in lsh.query(m):
            if other != cid and m.jaccard(sigs[other]) >= threshold:
                ra, rb = find(cid), find(other)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return {cid: find(cid) for cid in sigs}


# ---------------------------------------------------------------- main

def settings() -> dict:
    s = dict(DEFAULTS)
    try:
        s.update({k: v for k, v in json.loads(CONFIG.read_text())["design"]["minhash"].items()
                  if k in DEFAULTS and v is not None})
        s.update({k: v for k, v in json.loads(CONFIG.read_text())["design"].get("clean", {}).items() if k in DEFAULTS})
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    return s


def clean_docket(docket: str, spot_n: int, s: dict) -> dict:
    from datasketch import MinHash
    src = RAW / docket / "comments"
    files = sorted(src.glob("*.json"))
    if not files:
        sys.exit(f"no comments in {src}; run step 01 first")
    rows, originals = [], {}
    for f in files:
        a = json.loads(f.read_text(encoding="utf-8"))["data"]["attributes"]
        raw_text = to_text(a.get("comment"))
        text, red = scrub(raw_text, a.get("firstName"), a.get("lastName"))
        words = n_words(PLACEHOLDER.sub(" ", text))
        flags = {"withdrawn": bool(a.get("withdrawn")), "short": words < s["min_words"],
                 "attachment_only": words <= s["attachment_max_words"] and bool(ATTACH.search(raw_text))}
        rows.append({"id": f.stem, "docket": docket, "posted_date": (a.get("postedDate") or "")[:10],
                     "comment_on": a.get("commentOnDocumentId"), "words": words,
                     "agency_duplicate_count": a.get("duplicateComments"),
                     "usable": not any(flags.values()), "flags": flags, "redactions": dict(red), "text": text})
        originals[f.stem] = raw_text

    usable = [r for r in rows if r["usable"]]
    sigs = {}
    for r in usable:
        m = MinHash(num_perm=s["num_perm"], seed=s["seed"])
        m.update_batch(list(shingles(r["text"], s["shingle_words"])))
        sigs[r["id"]] = m
    by_t = {t: cluster(sigs, t, s["num_perm"]) for t in sorted(set(s["sensitivity"]) | {s["threshold_campaign"],
                                                                                         s["threshold_distinct"]})}
    camp, dist = by_t[s["threshold_campaign"]], by_t[s["threshold_distinct"]]
    size_c, size_d = Counter(camp.values()), Counter(dist.values())
    for r in rows:
        if r["usable"]:
            r["cluster"] = camp[r["id"]]
            r["cluster_size"] = size_c[camp[r["id"]]]
            r["distinct_ok"] = size_d[dist[r["id"]]] == 1
        else:
            r["cluster"], r["cluster_size"], r["distinct_ok"] = None, None, False

    out = CLEAN / docket
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comments.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_id = {r["id"]: r for r in rows}
    clusters = []
    for root, size in size_c.most_common():
        if size < 2:
            break
        members = sorted(cid for cid, c in camp.items() if c == root)
        clusters.append({"cluster": root, "size": size, "members": members,
                         "agency_duplicate_count_sum": sum(by_id[m]["agency_duplicate_count"] or 0 for m in members),
                         "excerpt": by_id[root]["text"][:400]})
    (out / "clusters.json").write_text(json.dumps(clusters, indent=1, ensure_ascii=False))

    red_total = Counter()
    for r in rows:
        red_total.update(r["redactions"])
    sens = {}
    for t, assign in by_t.items():
        sz = Counter(assign.values())
        sens[str(t)] = {"clusters_2plus": sum(1 for v in sz.values() if v >= 2),
                        "comments_in_clusters": sum(v for v in sz.values() if v >= 2),
                        "singletons": sum(1 for v in sz.values() if v == 1), "largest": sorted(sz.values())[-5:][::-1]}
    summary = {"docket": docket, "at": datetime.now(UTC).isoformat(timespec="seconds"), "settings": s,
               "raw": len(rows), "usable": len(usable),
               "dropped": {k: sum(r["flags"][k] for r in rows) for k in ("withdrawn", "short", "attachment_only")},
               "distinct_ok": sum(r["distinct_ok"] for r in rows),
               "agency_marked_duplicates": sum(1 for r in rows if (r["agency_duplicate_count"] or 0) > 0),
               "redactions": dict(red_total), "comments_with_redactions": sum(1 for r in rows if r["redactions"]),
               "clusters_by_threshold": sens}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    rng = random.Random(0)
    red_ids = [r["id"] for r in rows if r["redactions"]]
    plain_ids = [r["id"] for r in rows if not r["redactions"] and r["usable"]]
    pick = rng.sample(red_ids, min(spot_n, len(red_ids))) + rng.sample(plain_ids, min(spot_n // 3, len(plain_ids)))
    lines = [f"# Scrubbing spot-check: {docket}", "",
             "LOCAL ONLY. The BEFORE text contains personal details as published on regulations.gov. Do not share, "
             "commit or upload this file.", "",
             f"{len(pick)} comments: {min(spot_n, len(red_ids))} with a redaction, the rest with none (seed 0). "
             "Check that every name, address, phone, e-mail and signature in BEFORE is gone from AFTER, and that "
             "nothing else was removed. Record the result in data/PROVENANCE.md.", ""]
    for cid in pick:
        lines += [f"## {cid}  redactions: {by_id[cid]['redactions'] or 'none'}", "", "BEFORE:", "",
                  "> " + originals[cid].replace("\n", "\n> "), "", "AFTER:", "",
                  "> " + by_id[cid]["text"].replace("\n", "\n> "), ""]
    (out / "spotcheck.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def selftest() -> int:
    cases = [
        ("Call me at (555) 123-4567 or jo.doe@example.org.", None, None, ["[PHONE]", "[EMAIL]"], ["555", "@"]),
        ("I live at 42 North Elm Street, Apt 3 in town.", None, None, ["[ADDRESS]"], ["Elm"]),
        ("Mail: Springfield, IL 62701 please.", None, None, ["[ADDRESS]"], ["62701"]),
        ("My name is Ana Ruiz and I support this rule.", None, None, ["My name is [NAME] and"], ["Ruiz"]),
        ("To whom it may concern, I, Pablo Ortega, am writing in support.", None, None, ["I, [NAME],"], ["Ortega"]),
        ("I support the rule. Taylor Quinn wrote this.", "Taylor", "Quinn", ["[NAME] wrote"], ["Quinn"]),
        ("Please keep the rule.\nSincerely,\nTaylor Quinn\nSpringfield", None, None, ["Sincerely,\n[SIGNATURE]"],
         ["Quinn", "Springfield"]),
        ("Thank you for considering my views on this rule, which matters to me and to my family a great deal "
         "because we rely on it every day.", None, None, ["Thank you for considering"], ["[SIGNATURE]"]),
        ("This rule will hurt small farms.\n- Dana K.", None, None, ["[SIGNATURE]"], ["Dana"]),
        ("Keep the rule. Thank you, and I urge you to keep it because my town depends on it.", None, None,
         ["I urge you"], ["[SIGNATURE]"]),
        ("Keep the rule.\nRespectfully,\nDr. Lee Park, RN\nRetired nurse, Ohio", None, None, ["[SIGNATURE]"],
         ["Park"]),
        ("Reform drug policy.\n\nThank you for your attention to this matter.\n\nJo Avery\njo@example.org\n"
         "218 Thompson\nNew York , New York", "Jo", "Avery", ["matter.\n[SIGNATURE]"], ["Thompson", "New York"]),
        ("According to a 2019 National Highway Traffic Safety Administration study, it is safe.", None, None,
         ["2019 National Highway Traffic"], ["[ADDRESS]"]),
        ("Write to me at Boise, Idaho 83702 any time.", None, None, ["[ADDRESS]"], ["83702"]),
        ("We need this rule.\nThe reasons are\nsafety\ncost", None, None, ["safety\ncost"], ["[SIGNATURE]"]),
        ("Find the funds. Thanks, Morgan!", "MORGAN", "LEIGHTON", ["Find the funds. Thanks,"], ["Morgan"]),
        ("We would mark a step forward.", "Mark", "Stone", ["would mark a step"], ["[NAME]"]),
        ("I hope you will reconsider.", "Hope", "Will", ["I hope you will reconsider."], ["[NAME]"]),
        ("Dear Administrator Brooks-LaSure, I oppose this.", None, None, ["Brooks-LaSure"], ["[NAME]"]),
        ("My sister lived in a home in Dayton, Ohio, for years.", None, None, ["in [PLACE], for years"], ["Dayton"]),
        ("I work as an aide in Austin, TX.", None, None, ["in [PLACE]."], ["Austin"]),
        ("Doctors, OR nurses, must decide.", None, None, ["Doctors, OR nurses"], ["[PLACE]"]),
        ("In Texas, Florida, and Ohio, homes are closing.", None, None, ["Texas, Florida, and Ohio"], ["[PLACE]"]),
        ("Unfortunately, Texas has few nurses.", None, None, ["Unfortunately, Texas has"], ["[PLACE]"]),
        ("My mother is in a home In Dayton, Ohio.", None, None, ["home In [PLACE]."], ["Dayton"]),
        ("Please act now.\nSincerely,\nMaria Ann Lopez\nPO Box 12 Dayton, OH 45401\nRetired, Retired\nmaria@example.org",
         "Maria", "Lopez", ["Sincerely,\n[SIGNATURE]\nRetired, Retired"], ["Lopez", "Box", "@", "Dayton"]),
        ("Keep the rule.\nSincerely,\nSam Ortiz, RN\nSunrise Manor", "Sam", "Ortiz", ["[SIGNATURE]"],
         ["Sunrise", "Ortiz"]),
        ("Office of Personnel Management\n1900 E Street NW\nWashington, DC 20415\nI oppose this rule.", None, None,
         ["1900 E Street NW\nWashington, DC 20415"], ["[ADDRESS]"]),
        ("Drug Enforcement Administration\n8701 Morrissette Drive\nSpringfield, VA 22152\nPlease act.", None, None,
         ["Springfield, VA 22152"], ["[ADDRESS]"]),
        ("I live at home.\nSpringfield, VA 22152\nPlease act.", None, None, ["[ADDRESS]"], ["22152"]),
        ("I hope to serve one day.\nA Future Public Servant,\nMaria Lopez", "Maria", "Lopez",
         ["A Future Public Servant,\n[SIGNATURE]"], ["Lopez"]),
        ("Hello. my name is maria baily and i am a cna.", "Maria", "Bailey", ["my name is [NAME] and i am a cna"],
         ["maria", "baily"]),
        ("My name is not important here, the rule is.", None, None, ["My name is not important"], ["[NAME]"]),
        ("Find the funds now. helen!\nHelen Ortiz", "Helen", "Ortiz", ["[NAME]!"], ["helen", "Ortiz"]),
        ("I Rose baena I been here ten years.", "Rosa", "Baena", ["I [NAME] I been"], ["baena"]),
        ("Cuts in a facility means fewer aides.", "Ann", "Means", ["facility means fewer"], ["[NAME]"]),
        ("Staffing is too low now.\n\nSincerely", None, None, ["now.\n\nSincerely"], ["[SIGNATURE]"]),
        ("Keep telehealth for my husband.\nTRUST DOCTORS", "Maria", "Lopez", ["TRUST DOCTORS"], ["[SIGNATURE]"]),
        ("Stop this rule now.\nJOHN DOE", None, None, ["[SIGNATURE]"], ["DOE"]),
        ("Please protect telehealth now.\nUrgently,\nMaria Lopez", "Maria", "Lopez", ["Urgently,\n[SIGNATURE]"],
         ["Lopez"]),
        ("Thank you for your time and your work on this rule, which matters a great deal to my family.\n"
         "One of your MANY concerned citizens,\nMaria Lopez\nDenver, CO", "Maria", "Lopez",
         ["One of your MANY concerned citizens,\n[SIGNATURE]"], ["Lopez", "Denver"]),
        ("Please keep the rule.\nYour friend Sam,\nSam Ortiz", "Sam", "Ortiz", ["[SIGNATURE]"], ["Sam,", "Ortiz"]),
        ("I, Maria Ann Lopez, support it.", "Maria", "Lopez", ["I, [NAME], support"], ["Ann"]),
        ("Maria and Lopez agree.", "Maria", "Lopez", ["[NAME] and [NAME] agree"], []),
    ]
    bad = 0
    for text, first, last, must, must_not in cases:
        out, _ = scrub(text, first, last)
        ok = all(m in out for m in must) and not any(m in out for m in must_not)
        bad += not ok
        print(("ok   " if ok else "FAIL ") + repr(text[:50]) + ("" if ok else f"\n      -> {out!r}"))
    a = shingles("Dear [NAME], please protect the whales now and forever.", 5)
    b = shingles("Dear [NAME], please protect the whales now and forever.", 5)
    bad += a != b
    print(f"{len(cases) - bad} of {len(cases)} scrub cases passed")
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dockets", nargs="*")
    ap.add_argument("--spotcheck", type=int, default=30, help="redacted comments to show in spotcheck.md")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.dockets:
        ap.error("give at least one docket id, or --selftest")
    s = settings()
    for d in a.dockets:
        sm = clean_docket(d, a.spotcheck, s)
        c = sm["clusters_by_threshold"][str(s["threshold_campaign"])]
        print(f"{d}: {sm['raw']} raw, {sm['usable']} usable (dropped {sm['dropped']}); "
              f"{sm['distinct_ok']} distinct_ok; {c['clusters_2plus']} campaign clusters holding "
              f"{c['comments_in_clusters']} comments, largest {c['largest']}; "
              f"agency-marked duplicates {sm['agency_marked_duplicates']}; redactions {sm['redactions']}")
        print(f"  wrote {CLEAN / d}/ (spotcheck.md is local only)")
    return 0
