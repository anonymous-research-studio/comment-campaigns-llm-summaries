from campaign_coverage import clean, minhash_survival as M


def test_survival_counts_exact_copies_as_one():
    s = clean.settings()
    seed = "Please keep the current rule because it protects patients and lowers costs for small clinics everywhere"
    bg = ["Completely different text about tax relief for farmers and the price of fertilizer this year again",
          "Another unrelated comment on banking access for small businesses in rural towns across the region"]
    items = [{"source": "background", "text": b} for b in bg] + [{"source": "seed", "text": seed}] + \
            [{"source": "verbatim", "text": seed} for _ in range(4)]
    r = M.survival(items, s, [0.5, 0.9])
    assert [x["survivors"] for x in r] == [1, 1]
    assert r[0]["n"] == 5 and r[0]["merged_background"] == 0 and r[0]["jaccard_max"] == 1.0
