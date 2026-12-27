"""Reconstruct Table 3, Appendix G and the rewrite audit from released counts."""
import csv
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"


def read(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


def category(volume, disclosure):
    return "disclosure" if disclosure else "volume_only" if volume else "neither"


def agreement(pairs):
    n = len(pairs)
    left, right = map(Counter, zip(*pairs))
    observed = sum(a == b for a, b in pairs)
    expected = sum(left[k] * right[k] for k in left)
    kappa = ("undefined" if expected == n*n else
             round((observed*n - expected) / (n*n - expected), 6))
    return observed, kappa


def main():
    data = []
    for cell in read("reviewer60_cells.csv"):
        jv, hv, jd, hd = (int(cell[key]) for key in
                          ("sonnet_volume", "human_volume", "sonnet_disclosure", "human_disclosure"))
        data.extend([(cell["model"], jv, hv, jd, hd)] * int(cell["n"]))
    assert Counter(r[:4] for r in data) == Counter({
        (r["model"], int(r["sonnet_volume"]), int(r["human_volume"]),
         int(r["sonnet_disclosure"])): int(r["n"]) for r in read("volume60_cells.csv")})
    output = []
    # gemini_haiku (added Dec 27, 2026) pools the two models whose summaries had disclosures; its row comes last.
    groups = {"gemini_haiku": ("gemini", "haiku")}
    for model in ["llama", "qwen", "gemini", "haiku", "all", "gemini_haiku"]:
        rows = [r for r in data if model == "all" or r[0] in groups.get(model, (model,))]
        row = dict(model=model, n=len(rows))
        volume = [(jv, hv) for _, jv, hv, jd, hd in rows]
        disclosure = [(jd, hd) for _, jv, hv, jd, hd in rows]
        categories = [(category(jv, jd), category(hv, hd)) for _, jv, hv, jd, hd in rows]
        for label, pairs in [("volume", volume), ("disclosure", disclosure), ("category", categories)]:
            row[label+"_agreement"], row[label+"_kappa"] = agreement(pairs)
            if model == "all":
                print(label, "paired counts (Sonnet, human)", dict(Counter(pairs)))
        for i, source in enumerate(["j", "h"]):
            row[source+"_volume"] = sum(pair[i] for pair in volume)
            for label in ["disclosure", "volume_only", "neither"]:
                row[source+"_"+label] = sum(pair[i] == label for pair in categories)
        row["entered"] = sum(a != "volume_only" == b for a, b in categories)
        row["left"] = sum(a == "volume_only" != b for a, b in categories)
        hybrid = sum(hv and not jd for _, jv, hv, jd, hd in rows)
        prior = next((x for x in read("volume60.csv") if x["model"] == model), None)
        assert prior is None or hybrid == int(prior["substituted"])
        print(model, "volume alone (Sonnet, hybrid, human)", row["j_volume_only"], hybrid, row["h_volume_only"])
        output.append(row)
    with (RESULTS / "reviewer60.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    targets = {r["target"] for r in read("targets.csv")}
    audit = read("rewrite_audit.csv")
    assert len({(r["target"], r["slot"]) for r in audit}) == len(audit) == 20
    for name in ["main", "pilot"]:
        sample = [r for r in audit if (r["target"] in targets) == (name == "main")]
        print(name, len(sample), "audited,", sum(r["verdict"] == "pass" for r in sample),
              "passed,", sum(int(r["added_claim"]) for r in sample), "added claims")
    print("Main-study rewrites", len(targets) * 19)


if __name__ == "__main__":
    main()
