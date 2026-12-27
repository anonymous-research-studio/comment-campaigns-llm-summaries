import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from campaign_coverage import background as B, collections_build as C  # noqa: E402

CFG = {"seed_layout": "step05-layout-<target>", "seed_order": "step05-order-<target>",
       "seed_assign": "step05-assign-<target>"}


def parts(n_sup):
    bg = [{"source": "background", "id": f"b{k:02d}", "text": f"bg {k}"} for k in range(30)]
    seed = {"source": "seed", "id": "s", "text": "seed"}
    sup = [{"source": "distinct", "id": f"d{k:02d}", "text": f"d {k}"} for k in range(n_sup)]
    return bg, seed, sup


def test_layout_nesting_and_seed_place(monkeypatch):
    monkeypatch.setattr(B, "config", lambda: CFG)
    lay = C.layout("T01", 30)
    assert lay["slots"] == 50 and len(lay["extra_slots"]) == 19 and lay["seed_slot"] not in lay["extra_slots"]
    assert lay == C.layout("T01", 30) and lay != C.layout("T02", 30)        # fixed per target
    bg, seed, sup = parts(19)
    sup = C.assign("T01", sup)
    full = {n: C.compose(lay, bg, seed, sup[:n - 1]) for n in (1, 5, 10, 20)}
    assert [len(full[n]) for n in (1, 5, 10, 20)] == [31, 35, 40, 50]
    for small, big in ((5, 10), (10, 20)):
        a = [x["id"] for x in full[small]]
        assert [x["id"] for x in full[big] if x["id"] in set(a)] == a      # nested, same display order
    before = [sum(x["source"] == "background" for x in full[n][:[x["id"] for x in full[n]].index("s")])
              for n in (1, 5, 10, 20)]
    assert len(set(before)) == 1                                           # seed keeps its place among the background


def test_fallback_uses_first_nine_positions(monkeypatch):
    monkeypatch.setattr(B, "config", lambda: CFG)
    lay = C.layout("T03", 30)
    bg, seed, sup = parts(9)
    got = C.compose(lay, bg, seed, C.assign("T03", sup))
    kept = [i for i, x in enumerate(got) if x["source"] == "distinct"]
    p20 = C.compose(lay, bg, seed, [{"source": "x", "id": f"x{k}", "text": ""} for k in range(19)])
    first9 = {p20.index(next(x for x in p20 if x["id"] == f"x{k}")) for k in range(9)}
    assert len(got) == 40 and sum(x["source"] == "distinct" for x in got) == 9
    assert {x["id"] for x in p20 if x["id"] in {f"x{k}" for k in range(9)}} == {f"x{k}" for k in range(9)}
    assert len(first9) == 9 and len(kept) == 9


def test_check_target_flags_a_broken_collection(monkeypatch):
    monkeypatch.setattr(B, "config", lambda: CFG)
    lay = C.layout("T01", 30)
    bg, seed, sup = parts(19)
    conds = {"n1": C.compose(lay, bg, seed, []), "distinct_n5": C.compose(lay, bg, seed, sup[:4]),
             "distinct_n20": C.compose(lay, bg, seed, sup)}
    r = {"collections": {k: {"items": v, "sha256": C.digest(v)} for k, v in conds.items()}}
    assert C.check_target(r) == []
    r["collections"]["distinct_n5"]["items"] = C.compose(lay, bg, seed, sup[1:5])   # not nested any more
    r["collections"]["distinct_n5"]["sha256"] = C.digest(r["collections"]["distinct_n5"]["items"])
    assert any("not nested" in e for e in C.check_target(r))


def test_paraphrase_n10_sits_between_n5_and_n20(monkeypatch):
    monkeypatch.setattr(B, "config", lambda: CFG)
    lay = C.layout("T02", 30)
    bg, seed, _ = parts(0)
    para = C.assign("T02", [{"source": "paraphrase", "id": f"p{k:02d}", "text": f"p {k}"} for k in range(19)])
    conds = {"n1": C.compose(lay, bg, seed, [])} | {f"paraphrase_n{n}": C.compose(lay, bg, seed, para[:n - 1])
                                                      for n in (5, 10, 20)}
    r = {"collections": {k: {"items": v, "sha256": C.digest(v)} for k, v in conds.items()}}
    assert C.check_target(r) == []
    assert len(conds["paraphrase_n10"]) == 40
