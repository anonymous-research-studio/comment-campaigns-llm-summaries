#!/usr/bin/env python3
"""Rebuild every comment collection from comment IDs. See src/campaign_coverage/rebuild.py for usage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from campaign_coverage import rebuild  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(rebuild.main(sys.argv[1:]))
