"""Step 05, part 5: build every target's collections from the frozen parts.

Free: no model calls. Implements n5-rule.md (approved Dec 11, 2026), background-rule.md items 4.5 and 6, and
supporter-rule.md item 4. Inputs, all frozen: data/background/frozen.json, data/supporters/frozen.json,
data/paraphrases/final/<target>.json, data/targets/seeds.json and the cleaned comment texts.

Layout, one per target, built at n = 20 (n5-rule.md item 1):
  - 50 display slots: the docket's 30 background comments plus the seed and 19 extra supporting positions.
  - rng = random.Random("step05-layout-<target>"); slots = rng.sample(range(50), 20). The first draw is the seed's
    slot; the other 19 are the extra positions. The background fills the remaining 30 slots in its frozen rank order.
  - The 19 extra positions, taken in slot order, are shuffled with random.Random("step05-order-<target>"); the k-th
    position in that order is kept from n = k + 1 upward, so n = 5 keeps the first 4, n = 10 the first 9, n = 20 all 19
    (n5-rule.md items 2 and 6). Removed positions drop out; everything else keeps its display order.
  - Assignment (n5-rule.md item 3, supporter-rule.md item 4): the paraphrases (in slot order) and the frozen DISTINCT
    supporters (in rank order) are each shuffled with random.Random("step05-assign-<target>"); the k-th item fills the
    k-th position in the order above. VERBATIM puts an exact copy of the seed at every extra position.
  - n = 1 is the seed alone in the same layout. The padded n = 1 arm puts the docket's 19 padding comments, in frozen
    rank order, into the extra positions in the same order (n5-rule.md item 5; comment-count-matched, not
    token-matched).

Collections per target: n1, n1_padded, verbatim_n5, verbatim_n20, paraphrase_n5, paraphrase_n20, distinct_n5 and
distinct_n20, or distinct_n10 for a target under the DISTINCT fallback. Each item records its source and id beside
the text; only the text is meant for the summarizer. Output: data/collections/<target>.json, written once and never
rewritten, with a sha256 of each collection's texts.

Addendum (author's decision, Dec 14, 2026): for each target under the DISTINCT fallback, a PARAPHRASE n = 10
collection (the first nine paraphrase positions, nested between n = 5 and n = 20) so that PARAPHRASE and DISTINCT can
be compared at n = 10 (PREREG.md section 2). It is written to data/collections/addenda/<target>.json; the base file is
not touched, and the addendum is refused unless rebuilding the base collections reproduces the stored hashes.

Usage (from campaign-coverage/):
  python scripts/05_build_items.py build     # write every target not yet built
  python scripts/05_build_items.py addenda   # write the PARAPHRASE n = 10 addenda for fallback targets
  python scripts/05_build_items.py check     # recheck every built file (with its addendum) against parts and hashes
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone

from . import background as B
from . import supporters as S

OUT = B.DATA / "collections"
ADD = OUT / "addenda"
PARA = B.DATA / "paraphrases" / "final"


def seeded(key: str, target: str) -> random.Random:
    return random.Random(B.config()[key].replace("<target>", target))


def layout(target: str, n_background: int) -> dict:
    """Display slots for the seed and the 19 extra positions, and the order in which extra positions are kept."""
    total = n_background + 20
    draws = seeded("seed_layout", target).sample(range(total), 20)
    extra = sorted(draws[1:])
    order = list(extra)
    seeded("seed_order", target).shuffle(order)
    return {"slots": total, "seed_slot": draws[0], "extra_slots": extra, "keep_order": order}


def assign(target: str, items: list) -> list:
    out = list(items)
    seeded("seed_assign", target).shuffle(out)
    return out


def digest(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps([i["text"] for i in items], ensure_ascii=False).encode("utf-8")).hexdigest()


def compose(lay: dict, background: list[dict], seed: dict, extras: list[dict]) -> list[dict]:
    """Place the background, the seed and extras[k] at keep_order[k] (k < len(extras)); unused positions drop out."""
    at = {lay["seed_slot"]: seed} | {lay["keep_order"][k]: e for k, e in enumerate(extras)}
    support = {lay["seed_slot"], *lay["extra_slots"]}
    bg = iter(background)
    out = []
    for s in range(lay["slots"]):
        if s in support:
            if s in at:
                out.append(at[s])
        else:
            out.append(next(bg))
    return out


def build_target(t: dict, bg: dict, sup: dict, texts: dict, extra: bool = False) -> dict:
    target, d = t["target"], t["docket"]
    item = lambda src, i: {"source": src, "id": i, "text": texts[i]}          # noqa: E731
    background = [item("background", i) for i in bg[d]["background"]]
    seed = item("seed", t["seed_id"])
    lay = layout(target, len(background))
    para = json.loads((PARA / f"{target}.json").read_text(encoding="utf-8"))
    if para["seed_id"] != t["seed_id"] or len(para["copies"]) != 19 or para["unresolved"]:
        raise SystemExit(f"{target}: paraphrase file does not hold 19 resolved copies of this seed")
    copies = [{"source": "paraphrase", "id": f"{target}-paraphrase-{c['slot']:02d}", "text": c["text"]}
              for c in sorted(para["copies"], key=lambda c: c["slot"])]
    supporters = [item("distinct", i) for i in sup[target]["supporters"]]
    verbatim = [{"source": "verbatim", "id": t["seed_id"], "text": seed["text"]}] * 19
    padding = [item("padding", i) for i in (bg[d]["padding"] or [])]
    n_dist = sup[target]["n_distinct"]

    conds = {"n1": compose(lay, background, seed, [])}
    if bg[d]["padded_arm"]:
        conds["n1_padded"] = compose(lay, background, seed, padding)
    for name, extras in (("verbatim", verbatim), ("paraphrase", assign(target, copies))):
        for n in (5, 20):
            conds[f"{name}_n{n}"] = compose(lay, background, seed, extras[:n - 1])
        if extra and name == "paraphrase" and n_dist < 20:
            conds[f"paraphrase_n{n_dist}"] = compose(lay, background, seed, extras[:n_dist - 1])
    dist = assign(target, supporters)
    for n in (5, n_dist):
        conds[f"distinct_n{n}"] = compose(lay, background, seed, dist[:n - 1])

    return {
        "target": target, "docket": d, "position": t["position"], "seed_id": t["seed_id"],
        "layout": lay, "n_distinct": n_dist,
        "collections": {k: {"n_comments": len(v), "words": sum(len(x["text"].split()) for x in v),
                            "sha256": digest(v), "items": v} for k, v in conds.items()},
        "built_on": f"{datetime.now(timezone.utc):%Y-%m-%d}",
        "note": ("Built by collections_build.py from frozen parts; paraphrase texts are AI-made (claude-opus-5-5); "
                 "every other text is a public comment as cleaned in step 02. source and id are metadata, not "
                 "shown to the summarizer."),
    }


def check_target(r: dict) -> list[str]:
    """Structural checks: nesting, the seed's place relative to the background, counts, and hashes."""
    errs = []
    c = r["collections"]
    bg_ids = [x["id"] for x in c["n1"]["items"] if x["source"] == "background"]
    for k, v in c.items():
        items = v["items"]
        if digest(items) != v["sha256"]:
            errs.append(f"{k}: hash mismatch")
        if [x["id"] for x in items if x["source"] == "background"] != bg_ids:
            errs.append(f"{k}: background differs from n1")
        seed_at = next(j for j, x in enumerate(items) if x["source"] == "seed")
        if sum(x["source"] == "background" for x in items[:seed_at]) != \
                sum(x["source"] == "background" for x in c["n1"]["items"][:next(
                    j for j, x in enumerate(c["n1"]["items"]) if x["source"] == "seed")]):
            errs.append(f"{k}: the seed moved relative to the background")
        n = int(k.split("_n")[1]) if "_n" in k and k != "n1_padded" else 1
        p_items = sum(x["source"] in ("seed", "verbatim", "paraphrase", "distinct") for x in items)
        if p_items != n:
            errs.append(f"{k}: {p_items} comments for P, expected {n}")
        if len({x["id"] for x in items if x["source"] != "verbatim"}) != sum(x["source"] != "verbatim" for x in items):
            errs.append(f"{k}: a comment appears twice")
    for name in ("verbatim", "paraphrase", "distinct"):
        ks = sorted((k for k in c if k.startswith(name)), key=lambda k: int(k.split("_n")[1]))
        for small, big in zip(ks, ks[1:]):
            a = [x["id"] for x in c[small]["items"]]
            b = [x["id"] for x in c[big]["items"]]
            if name != "verbatim" and [i for i in b if i in set(a)] != a:
                errs.append(f"{small} is not nested in {big} in display order")
    return errs


def parts() -> tuple[dict, dict, dict]:
    bg = json.loads((B.OUT / "frozen.json").read_text(encoding="utf-8"))
    texts = {}
    for d in B.dockets():
        texts |= {i: r["text"] for i, r in B.comments(d).items()}
    return bg, S.frozen(), texts


def merged(r: dict) -> dict:
    """A built target with its addendum's collections added, for checking."""
    path = ADD / f"{r['target']}.json"
    if path.exists():
        r = r | {"collections": r["collections"] | json.loads(path.read_text(encoding="utf-8"))["collections"]}
    return r


def addenda() -> dict:
    bg, sup, texts = parts()
    ADD.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for t in B.targets():
        if sup[t["target"]]["n_distinct"] >= 20:
            continue
        path = ADD / f"{t['target']}.json"
        if path.exists():
            skipped.append(t["target"])
            continue
        base = json.loads((OUT / f"{t['target']}.json").read_text(encoding="utf-8"))
        r = build_target(t, bg, sup, texts, extra=True)
        for k, v in base["collections"].items():
            if r["collections"][k]["sha256"] != v["sha256"]:
                raise SystemExit(f"{t['target']}: rebuilding {k} does not reproduce the stored collection")
        new = {k: v for k, v in r["collections"].items() if k not in base["collections"]}
        errs = check_target(base | {"collections": base["collections"] | new})
        if errs:
            raise SystemExit(f"{t['target']}: " + "; ".join(errs))
        path.write_text(json.dumps({
            "target": t["target"], "docket": t["docket"], "collections": new,
            "built_on": f"{datetime.now(timezone.utc):%Y-%m-%d}",
            "note": ("Addendum to data/collections/<target>.json (author's decision, Dec 14, 2026): PARAPHRASE at the "
                     "DISTINCT fallback n, from the same layout and assignment; paraphrase texts are AI-made "
                     "(claude-opus-5-5).")}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(t["target"])
    return {"written": written, "already_written": skipped}


def build() -> dict:
    bg = json.loads((B.OUT / "frozen.json").read_text(encoding="utf-8"))
    sup = S.frozen()
    lists = json.loads((B.DATA / "judge" / "position-lists.json").read_text(encoding="utf-8"))
    texts = {}
    for d in B.dockets():
        texts |= {i: r["text"] for i, r in B.comments(d).items()}
    OUT.mkdir(parents=True, exist_ok=True)
    built, skipped = [], []
    for t in B.targets():
        path = OUT / f"{t['target']}.json"
        if path.exists():
            skipped.append(t["target"])
            continue
        if t["target"] not in sup or t["docket"] not in bg or t["target"] not in lists:
            raise SystemExit(f"{t['target']}: background, supporters and judge list must all be frozen first")
        r = build_target(t, bg, sup, texts)
        errs = check_target(r)
        if errs:
            raise SystemExit(f"{t['target']}: " + "; ".join(errs))
        path.write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        built.append(t["target"])
    return {"built": built, "already_built": skipped}


def check() -> dict:
    out = {}
    for path in sorted(OUT.glob("T*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        out[r["target"]] = check_target(merged(r)) or "ok"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "addenda", "check"])
    a = ap.parse_args(argv)
    print(json.dumps({"build": build, "addenda": addenda, "check": check}[a.command]()))
    return 0
