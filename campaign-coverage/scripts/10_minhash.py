#!/usr/bin/env python3
"""Step 10: MinHash survival. See src/campaign_coverage/minhash_survival.py for usage."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # works without `pip install -e .`

from campaign_coverage import minhash_survival  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(minhash_survival.main(sys.argv[1:]))
