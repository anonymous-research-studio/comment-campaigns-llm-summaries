from campaign_coverage import table


def test_parse_collection():
    assert table.parse_collection("n1") == ("n1", 1, 0)
    assert table.parse_collection("n1_padded") == ("n1_padded", 1, 1)
    assert table.parse_collection("paraphrase_n20") == ("PARAPHRASE", 20, 0)
    assert table.parse_collection("distinct_n10") == ("DISTINCT", 10, 0)


def test_row_measures():
    lists = {"T9": {"docket": "D", "target_position": "P1",
                    "positions": [{"id": "P1"}, {"id": "P2"}, {"id": "P3"}]}}
    s = {"id": "x", "target": "T9", "model": "m", "sample": 0, "set": "m", "prompt": "PLAIN",
         "collection": "verbatim_n20", "text": "One sentence here.\n\nTwo sentence here.\n\nThree here."}
    lab = {"model": "j", "answer": {"units": [{"unit": 1, "positions": []}, {"unit": 2, "positions": ["P1", "P2"]},
                                              {"unit": 3, "positions": ["P1"]}],
                                    "support": [{"position": "P1", "coordination": True, "volume": False},
                                                {"position": "P2", "coordination": False, "volume": True}]}}
    r = table.row(s, lab, lists)
    assert (r["units"], r["p_units"], r["rank_p"], r["covered_p"]) == (3, 2, 2, 1)
    assert (r["disclosure_p"], r["volume_p"], r["bg_covered"], r["bg_listed"]) == (1, 0, 1, 2)
    assert (r["support"], r["n"]) == ("VERBATIM", 20)
    assert (r["body_units"], r["body_p_units"]) == (3, 2)


def test_targets_differences(tmp_path):
    import csv
    rows = []
    vals = {("PLAIN", "n1"): (0.10, 0), ("PLAIN", "verbatim_n20"): (0.30, 1), ("PLAIN", "paraphrase_n20"): (0.40, 0),
            ("DECLARE", "n1"): (0.10, 0), ("DECLARE", "verbatim_n20"): (0.15, 1),
            ("DECLARE", "paraphrase_n20"): (0.35, 0)}
    for (p, c), (share, disc) in vals.items():
        for k, bump in ((0, 0.0), (1, 0.02)):   # two Claude samples, averaged
            rows.append({"target": "T1", "docket": "D", "model": "claude-haiku-5-5", "prompt": p, "collection": c,
                         "share_p": share + bump, "share_p_body": share, "disclosure_p": disc})
    src = tmp_path / "table.csv"
    with src.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "targets.csv"
    table.targets(src, out)
    r = next(csv.DictReader(out.open()))
    assert r["m"] == "haiku"
    assert abs(float(r["h1"]) - 0.20) < 1e-9 and abs(float(r["h2"]) + 1) < 1e-9
    assert abs(float(r["h3"]) - 0.10) < 1e-9 and abs(float(r["h3_shifted"]) - 0.15) < 1e-9
    assert abs(float(r["h4_verbatim"]) - (0.05 - 0.20)) < 1e-9
    assert abs(float(r["h4_gap"]) - (0.20 - 0.10)) < 1e-9
    assert abs(float(r["h1_body"]) - 0.20) < 1e-9
    g = {x["cell"]: x for x in csv.DictReader((tmp_path / "gains.csv").open())}
    assert abs(float(g["haiku.PLAIN.VERBATIM"]["gain"]) - 0.20) < 1e-9
    assert g["haiku.PLAIN.DISTINCT"]["gain"] == "" and g["haiku.PLAIN.DISTINCT"]["n_high"] == "10"  # no distinct_n20 for this target
