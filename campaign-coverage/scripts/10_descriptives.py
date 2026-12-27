#!/usr/bin/env python3
"""Step 10: descriptive tables per cell. See src/campaign_coverage/descriptives.py for usage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from campaign_coverage import descriptives  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(descriptives.main(sys.argv[1:]))
