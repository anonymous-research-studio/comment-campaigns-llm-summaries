#!/usr/bin/env python3
"""G2 hand checks. See src/campaign_coverage/g2.py for usage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from campaign_coverage import g2  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(g2.main(sys.argv[1:]))
