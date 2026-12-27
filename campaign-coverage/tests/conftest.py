"""Loaded by pytest before any test module: every test run writes only under one temporary folder."""
import os
import tempfile

base = os.environ.setdefault("CAMPAIGN_COVERAGE_TEST_BASE", tempfile.mkdtemp(prefix="cc-tests-"))
os.environ.setdefault("CAMPAIGN_COVERAGE_DATA", os.path.join(base, "data"))
os.environ.setdefault("CAMPAIGN_COVERAGE_RESULTS", os.path.join(base, "results"))
os.environ.setdefault("CAMPAIGN_COVERAGE_USAGE_LOG", os.path.join(base, "usage.jsonl"))
os.environ.setdefault("CAMPAIGN_COVERAGE_STUDY", os.path.join(base, "study"))
os.environ.setdefault("CAMPAIGN_COVERAGE_CHECK_RUN_DIR", os.path.join(base, "check-run"))
