#!/usr/bin/env python3
"""Step 05 background and padding. See src/campaign_coverage/background.py for usage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from campaign_coverage import background  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(background.main(sys.argv[1:]))
