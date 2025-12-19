from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow running this script directly (so `medsafe/` is importable).
sys.path.append(str(Path(__file__).resolve().parents[1]))

from medsafe.config import DEFAULT_PATHS
from medsafe.openfda import download_labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Download FDA drug label JSON via OpenFDA")
    parser.add_argument(
        "--drugs",
        nargs="+",
        required=True,
        help="Drug names to download (generic or brand). Example: metformin ibuprofen warfarin",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="How many matching labels to download per drug name (default: 1)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(DEFAULT_PATHS.raw_dir),
        help="Output directory (default: data/raw)",
    )

    args = parser.parse_args()
    out_dir = Path(args.out)

    written = download_labels(names=args.drugs, out_dir=out_dir, per_name_limit=args.limit)

    print(f"Downloaded {len(written)} label file(s) into: {out_dir}")
    for p in written:
        print(f"- {p}")

    if not written:
        print("No results. Try different spellings (e.g., acetaminophen instead of paracetamol).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
