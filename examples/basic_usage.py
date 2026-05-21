"""Minimal end-to-end example for segment-finder.

Run from the repo root:

    python examples/basic_usage.py            # rule-based only
    python examples/basic_usage.py --llm      # also add LLM profiles (needs a key + extra)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from segment_finder import find_segments
from segment_finder.llm import enrich_segments

DATA = Path(__file__).parent / "sample_users.csv"


def main() -> None:
    df = pd.read_csv(DATA)
    print(f"Loaded {len(df)} users with columns: {list(df.columns)}\n")

    # Discover segments (k chosen automatically).
    result = find_segments(df)
    print(f"Found {result.n_segments} segments · separation: {result.quality_band}\n")

    # Optional LLM enrichment.
    if "--llm" in sys.argv:
        result = enrich_segments(result, backend="claude")

    for seg in result.segments:
        print(f"Segment {seg.id}: {seg.label}  ({seg.size} users, {seg.share_pct}%)")
        for fp in seg.distinctive_features[:3]:
            print(f"    - {fp.name}: {fp.direction}  [{fp.detail}]")
        if seg.llm_profile:
            print(f"    LLM name: {seg.llm_profile.name}")
            print(f"    LLM summary: {seg.llm_profile.summary}")
        print()


if __name__ == "__main__":
    main()
