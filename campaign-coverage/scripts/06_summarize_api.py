#!/usr/bin/env python3
"""Step 06 API summaries. See src/campaign_coverage/summarize_api.py for usage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from campaign_coverage import summarize_api  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(summarize_api.main(sys.argv[1:]))
