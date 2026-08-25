import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C

import pandas as pd


def run(output_dir: Path | None = None, fmt: str = "parquet") -> None:
    if not C.FAKEDDIT_CLEAN.exists():
        raise FileNotFoundError(
            f"{C.FAKEDDIT_CLEAN} not found. Run clean_fakeddit.py first — "
            f"this script only splits an already-cleaned file, it doesn't "
            f"create one."
        )

    df = pd.read_parquet(C.FAKEDDIT_CLEAN)

    if "split" not in df.columns:
        raise ValueError(
            f"No 'split' column found in {C.FAKEDDIT_CLEAN}. "
            f"Re-run clean_fakeddit.py (Step 10 adds this column)."
        )

    out_dir = output_dir or (C.FAKEDDIT_CLEAN.parent)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Source: {C.FAKEDDIT_CLEAN}  ({len(df)} total rows)")
    print(f"Output dir: {out_dir}")
    print(f"Format: {fmt}\n")

    for split_name in ("train", "val", "test"):
        subset = df[df["split"] == split_name].copy()
        if subset.empty:
            print(f"  {split_name}: 0 rows — skipped (nothing to write)")
            continue

        out_path = out_dir / f"fakeddit_{split_name}.{fmt}"
        if fmt == "parquet":
            subset.to_parquet(out_path, index=False)
        elif fmt == "csv":
            subset.to_csv(out_path, index=False)
        else:
            raise ValueError(f"Unsupported format: {fmt!r} (use 'parquet' or 'csv')")

        pct_real = (subset["label"] == 1).mean() * 100
        print(
            f"  {split_name:<5}  rows: {len(subset):5d}  "
            f"real: {pct_real:.1f}%  fake: {100 - pct_real:.1f}%  "
            f"→ {out_path}"
        )

    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(
        description="One-off export of fakeddit_clean.parquet's train/val/test "
                     "splits into three separate physical files."
    )
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Where to write the split files (default: same folder "
                             "as fakeddit_clean.parquet)")
    parser.add_argument("--format", type=str, default="parquet",
                        choices=["parquet", "csv"],
                        help="Output file format (default: parquet)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else None
    run(output_dir=output_dir, fmt=args.format)


if __name__ == "__main__":
    main()
