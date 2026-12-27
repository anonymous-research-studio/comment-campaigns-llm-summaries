"""Folder locations, relative to the campaign-coverage/ root."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / "resources"
RESULTS = Path(os.environ.get("CAMPAIGN_COVERAGE_RESULTS") or ROOT / "results")   # override for tests only
CONFIG = RESOURCES / "config.json"
ENV = ROOT / ".env"                          # API keys; read in code only, never printed, never committed
DATA = Path(os.environ.get("CAMPAIGN_COVERAGE_DATA") or ROOT.parent / "data")   # override for tests only
RAW = DATA / "raw"                           # downloaded docket comments, as published (not committed, not released)
CLEAN = DATA / "clean"                       # personal details stripped, clustered (release only within the terms)
ITEMS = RESOURCES / "items.jsonl"            # docket items with all conditions built

if "pytest" in __import__("sys").modules and not os.environ.get("CAMPAIGN_COVERAGE_DATA"):
    raise RuntimeError("tests must set CAMPAIGN_COVERAGE_DATA (tests/conftest.py does), so they never touch real data")
