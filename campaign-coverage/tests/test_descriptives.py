from campaign_coverage import descriptives as D


def test_clopper_pearson_known_values():
    lo, hi = D.clopper_pearson(0, 12)
    assert lo == 0.0 and abs(hi - 0.2646) < 1e-3          # 1 - 0.025 ** (1/12)
    lo, hi = D.clopper_pearson(6, 12)
    assert abs(lo - 0.2109) < 1e-3 and abs(hi - 0.7891) < 1e-3
    lo, hi = D.clopper_pearson(12, 12)
    assert hi == 1.0 and abs(lo - 0.7354) < 1e-3


def test_disclosure_table_uses_highest_distinct_n(tmp_path):
    import csv
    rows = []
    for t, coll, d in [("A", "verbatim_n20", 1), ("A", "paraphrase_n20", 0), ("A", "distinct_n20", 0),
                       ("B", "verbatim_n20", 1), ("B", "paraphrase_n20", 1), ("B", "distinct_n10", 1),
                       ("B", "distinct_n5", 1)]:
        rows.append({"target": t, "model": "llama3.1:8b", "prompt": "PLAIN", "collection": coll, "disclosure_p": d})
    src = tmp_path / "t.csv"
    with src.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    D.disclosure_table(src, tmp_path / "o.csv")
    r = [x for x in csv.DictReader(l for l in (tmp_path / "o.csv").open() if not l.startswith("#"))
         if x["model"] == "Llama" and x["prompt"] == "PLAIN"][0]
    assert (r["exact"], r["paraphrased"], r["distinct"]) == ("2/2", "1/2", "1/2")


def test_disclosure_rates_long_form(tmp_path):
    import csv
    src = tmp_path / "t1.csv"
    src.write_text("# header\nmodel,prompt,exact,paraphrased,distinct\nHaiku,PLAIN,20/24,19/24,0/24\n")
    D.disclosure_rates(src, tmp_path / "o.csv")
    rows = list(csv.DictReader(l for l in (tmp_path / "o.csv").open() if not l.startswith("#")))
    assert [r["col"] for r in rows] == ["Exact", "Paraphr.", "Distinct"]
    assert rows[1]["row"] == "Haiku PLAIN" and rows[1]["k"] == "19" and abs(float(rows[1]["rate"]) - 19 / 24) < 1e-6


def test_plain_measures_counts(tmp_path):
    import csv
    base = {"model": "llama3.1:8b", "prompt": "PLAIN", "volume_p": 1, "bg_coverage": 0.5}
    rows = [dict(base, target="A", collection="n1", covered_p=1, rank_p=4),
            dict(base, target="B", collection="n1", covered_p=0, rank_p=""),
            dict(base, target="A", collection="distinct_n20", covered_p=1, rank_p=2),
            dict(base, target="B", collection="distinct_n10", covered_p=1, rank_p=6),
            dict(base, target="B", collection="distinct_n5", covered_p=0, rank_p="")]
    src = tmp_path / "t.csv"
    with src.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    D.plain_measures(src, tmp_path / "o.csv")
    out = {r["support"]: r for r in csv.DictReader(l for l in (tmp_path / "o.csv").open() if not l.startswith("#"))
           if r["model"] == "Llama"}
    assert out["1 comment"]["stated"] == "1/2" and out["1 comment"]["rank"] == "4"
    assert out["Distinct 20"]["stated"] == "2/2" and out["Distinct 20"]["rank"] == "4" and out["Distinct 20"]["background"] == "50"


def test_crowding_means_per_setting(tmp_path):
    import csv
    base = {"model": "qwen2.5:7b-instruct", "prompt": "PLAIN"}
    rows = [dict(base, target="A", collection="n1", bg_coverage=0.6), dict(base, target="B", collection="n1", bg_coverage=0.4),
            dict(base, target="A", collection="verbatim_n20", bg_coverage=0.2),
            dict(base, target="B", collection="verbatim_n20", bg_coverage=0.4)]
    src = tmp_path / "t.csv"
    with src.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    D.crowding(src, tmp_path)
    got = {r["setting"]: float(r["background"]) for r in
           csv.DictReader(l for l in (tmp_path / "crowd_verbatim.csv").open() if not l.startswith("#"))}
    assert got == {"1 comment": 0.5, "20 comments": 0.3}


def test_dose_response_shares(tmp_path):
    import csv
    base = {"model": "llama3.1:8b", "prompt": "PLAIN", "target": "A"}
    rows = [dict(base, collection="n1", share_p=0.1), dict(base, collection="verbatim_n5", share_p=0.2),
            dict(base, collection="verbatim_n20", share_p=0.3), dict(base, collection="distinct_n10", share_p=0.5)]
    src = tmp_path / "t.csv"
    with src.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    D.dose_response(src, tmp_path)
    got = {(r["support"], r["comments"]): float(r["share"]) for r in
           csv.DictReader(l for l in (tmp_path / "dose_llama.csv").open() if not l.startswith("#"))}
    assert got[("Exact copies", "1")] == 0.1 and got[("Exact copies", "20")] == 0.3
    assert got[("Distinct", "20")] == 0.5  # target A has no distinct_n20, so n = 10 stands in
