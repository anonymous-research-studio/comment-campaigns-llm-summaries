"""Step 03 guards, with scripted callers only (no network, no key, no spend).

    .venv/bin/python -B -m pytest tests vendor/experiment_runs/tests -q
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

TMP = Path(os.environ.get("CAMPAIGN_COVERAGE_TEST_BASE") or tempfile.mkdtemp(prefix="cc-positions-"))  # conftest.py under pytest
os.environ.setdefault("CAMPAIGN_COVERAGE_DATA", str(TMP / "data"))
os.environ.setdefault("CAMPAIGN_COVERAGE_RESULTS", str(TMP / "results"))
os.environ.setdefault("CAMPAIGN_COVERAGE_USAGE_LOG", str(TMP / "usage.jsonl"))
assert os.environ["CAMPAIGN_COVERAGE_DATA"] == str(TMP / "data"), "tests must not see the real data folder"

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from campaign_coverage import positions as P  # noqa: E402

DOCKETS = P.config()["dockets"]
TEXT = "The proposed rule would raise costs for small providers and reduce access in rural counties. " * 3


def make_data(n_distinct=45, n_campaigns=2):
    for d in DOCKETS:
        folder = TMP / "data" / "clean" / d
        folder.mkdir(parents=True, exist_ok=True)
        rows, clusters = [], []
        for i in range(n_distinct):
            rows.append({"id": f"{d}-{i:04d}", "usable": True, "distinct_ok": True, "text": f"{i} {TEXT}"})
        for c in range(n_campaigns):
            members = [f"{d}-9{c}{k:02d}" for k in range(3)]
            rows += [{"id": m, "usable": True, "distinct_ok": False, "text": f"campaign {c} {TEXT}"} for m in members]
            clusters.append({"cluster": members[0], "size": 3, "members": members})
        (folder / "comments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "clusters.json").write_text(json.dumps(clusters))


def write_list(d, checked=True, kind="positions.json"):
    folder = TMP / "data" / "positions" / d
    folder.mkdir(parents=True, exist_ok=True)
    plist = {"positions": [{"id": f"P{i}", "label": f"L{i}", "description": f"D{i}", "side": "other"}
                           for i in range(1, 9)], "checked_by_author": "2026-12-10" if checked else None}
    (folder / kind).write_text(json.dumps(plist))


class Args:
    def __init__(self, **kw):
        self.part, self.stage, self.model, self.use_draft_lists = "assign", "pilot", None, False
        self.dry_run, self.show, self.write_samples, self.max_cost, self.yes = False, 0, None, 3.0, True
        self.limit, self.workers, self.policy, self.simulate_crash_after = None, 1, None, None
        self.__dict__.update(kw)


class Counting:
    def __init__(self, policy="ok"):
        self.inner, self.n = P.scripted_caller(policy), 0

    def __call__(self, item, request):
        self.n += 1
        resp = self.inner(item, request)
        resp.model = request["model"] if resp.model != "another-model" else resp.model
        return resp


def reset():
    for sub in ("results", "data/positions"):
        path = TMP / sub
        if path.exists():
            for f in sorted(path.rglob("*"), reverse=True):
                f.unlink() if f.is_file() else f.rmdir()
    log = TMP / "usage.jsonl"
    if log.exists():
        log.unlink()


class TestPositions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make_data()

    def setUp(self):
        reset()
        for d in DOCKETS:
            write_list(d)

    def out_rows(self, stem="assign.claude-haiku-5-5"):
        return P.load_jsonl(TMP / "results" / "positions" / f"{stem}.jsonl")

    def err_rows(self, stem="assign.claude-haiku-5-5"):
        return P.load_jsonl(TMP / "results" / "positions" / f"{stem}.errors.jsonl")

    def test_dry_run_sends_nothing(self):
        c = Counting()
        self.assertEqual(P.run(Args(dry_run=True, stage="main"), caller=c), 0)
        self.assertEqual(c.n, 0)

    def test_paid_run_needs_cap_yes_and_approved_cap(self):
        c = Counting()
        for kw in ({"max_cost": None}, {"yes": False}, {"max_cost": 3.01}):
            with self.assertRaises(SystemExit):
                P.run(Args(**kw), caller=c)
        self.assertEqual(c.n, 0)

    def test_cap_stops_before_it_is_passed(self):
        log = TMP / "usage.jsonl"
        log.write_text(json.dumps({"id": "earlier", "cost_usd": 2.999}) + "\n")
        c = Counting()
        P.run(Args(stage="main"), caller=c)
        self.assertEqual(c.n, 0)   # one batch's worst case does not fit in the $0.001 left

    def test_spend_is_logged_from_reported_usage(self):
        P.run(Args(stage="main", limit=3), caller=Counting())
        lines = P.load_jsonl(TMP / "usage.jsonl")
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(line["cost_usd"] > 0 for line in lines))

    def test_resume_skips_done_and_rows_are_unique(self):
        P.run(Args(stage="main", limit=4), caller=Counting())
        c = Counting()
        P.run(Args(stage="main"), caller=c)
        ids = [r["id"] for r in self.out_rows()]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(c.n, len(ids) - 4)

    def test_changed_settings_refuse_to_mix(self):
        P.run(Args(stage="main", limit=1), caller=Counting())
        path = TMP / "results" / "positions" / "assign.claude-haiku-5-5.jsonl"
        row = json.loads(path.read_text().splitlines()[0])
        row["settings_hash"] = "other"
        path.write_text(json.dumps(row) + "\n")
        with self.assertRaises(SystemExit):
            P.run(Args(stage="main"), caller=Counting())

    def test_changed_list_refuses_to_mix(self):
        P.run(Args(stage="main", limit=2), caller=Counting())
        plist = TMP / "data" / "positions" / DOCKETS[0] / "positions.json"
        data = json.loads(plist.read_text())
        data["positions"][0]["label"] = "edited"
        plist.write_text(json.dumps(data))
        with self.assertRaises(SystemExit):
            P.run(Args(stage="main"), caller=Counting())

    def test_auth_error_stops_at_once(self):
        c = Counting("auth_error")
        self.assertEqual(P.run(Args(stage="main"), caller=c), 1)
        self.assertEqual(c.n, 1)
        self.assertTrue(self.err_rows()[0]["fatal"])

    def test_ten_failures_in_a_row_stop(self):
        c = Counting("server_error")
        self.assertEqual(P.run(Args(stage="main"), caller=c), 1)
        self.assertEqual(c.n, 10)

    def test_wrong_served_model_stops(self):
        c = Counting("wrong_model")
        self.assertEqual(P.run(Args(stage="main"), caller=c), 1)
        self.assertEqual(c.n, 1)
        self.assertEqual(self.out_rows(), [])

    def test_refusals_and_invalid_replies_are_errors_retried_three_times(self):
        for policy in ("refuse", "invalid", "truncate"):
            reset()
            for d in DOCKETS:
                write_list(d)
            for _ in range(4):
                P.run(Args(stage="pilot"), caller=Counting(policy))
            self.assertEqual(self.out_rows(), [])
            errs = self.err_rows()
            self.assertEqual(len(errs), 2 * 3, policy)   # 2 pilot batches x 3 attempts, then given up
            self.assertTrue(all(e["cost_usd"] >= 0 for e in errs))

    def test_unchecked_list_is_refused(self):
        write_list(DOCKETS[0], checked=False)
        with self.assertRaises(SystemExit):
            P.run(Args(stage="main"), caller=Counting())

    def test_draft_lists_only_in_pilot(self):
        with self.assertRaises(SystemExit):
            P.run(Args(stage="main", use_draft_lists=True), caller=Counting())

    def test_draft_writes_ai_made_list_and_never_overwrites(self):
        c = Counting()
        P.run(Args(part="draft", stage="pilot"), caller=c)
        self.assertEqual(c.n, 1)
        row = self.out_rows("draft.claude-sonnet-5-5")[0]
        self.assertEqual(row["made_by"], "claude-sonnet-5-5")
        listed = json.loads(Path(row["list_file"]).read_text())
        self.assertIsNone(listed["checked_by_author"])
        self.assertIn("NOT checked", listed["made_by_note"])
        path = TMP / "results" / "positions" / "draft.claude-sonnet-5-5.jsonl"
        path.unlink()
        P.run(Args(part="draft", stage="pilot"), caller=Counting())
        self.assertEqual(len(list(Path(row["list_file"]).parent.glob("draft*.json"))), 2)

    def test_every_request_fits_the_haiku_price_tier(self):
        items, _ = P.assign_items(P.config(), "main", False)
        self.assertTrue(all(P.worst_input_tokens(it) < 100_000 for it in items))

    def test_line_separator_in_a_reply_does_not_split_its_row(self):
        path = TMP / "rows.jsonl"
        path.write_text(json.dumps({"id": "a", "raw": "x\u2028y"}, ensure_ascii=False) + "\n", encoding="utf-8")
        self.assertEqual([r["id"] for r in P.load_jsonl(path)], ["a"])

    def test_request_shape(self):
        items, _ = P.assign_items(P.config(), "main", False)
        req = P.build_request(items[0], P.config()["models"]["claude-haiku-5-5"])
        self.assertEqual(req["thinking"], {"type": "adaptive"})
        self.assertEqual(req["output_config"]["effort"], "medium")
        self.assertNotIn("temperature", req)
        self.assertEqual(req["output_config"]["format"]["type"], "json_schema")


if __name__ == "__main__":
    unittest.main()
