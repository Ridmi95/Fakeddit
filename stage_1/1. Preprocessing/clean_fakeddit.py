from __future__ import annotations

# ── Standard library ──────────────────────────────────────────────────────────
import logging
import re
import sys
from pathlib import Path
from typing import Optional

# ── Third-party ───────────────────────────────────────────────────────────────
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ── Project config ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C

# ── Stage directories ─────────────────────────────────────────────────────────
dirs        = C.ensure_stage_dirs("cleaning")   
STAGE_DIR   = dirs["path"]        

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  LABEL COLUMN REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

_LABEL_COLUMNS: dict[str, dict] = {
    "2_way_label": {
        "transform": lambda s: s.astype(int),
        "desc": "already binary",
    },
    "3_way_label": {
        "transform": lambda s: (s.astype(int) == 2).astype(int),
        "desc": "2→1 (real), 0/1→0 (fake)",
    },
    
}


def _normalise_text(value: object) -> str:

    if not isinstance(value, str):
        return ""
    text = re.sub(r"http\S+", "", value)
    return re.sub(r"\s+", " ", text).strip()


def _build_input_text(row: pd.Series) -> str:
    title = _normalise_text(row.get("title", ""))
    clean = _normalise_text(row.get("clean_title", ""))

    # If both are empty
    if not title and not clean:
        return ""

    # If only one exists
    if not title:
        return clean
    if not clean:
        return title

    # Normalize for comparison (stronger than just lower())
    def normalize_for_compare(s: str) -> str:
        return re.sub(r"[^\w\s]", "", s).lower().strip()

    t_norm = normalize_for_compare(title)
    c_norm = normalize_for_compare(clean)

    # If essentially same content → do NOT duplicate
    if t_norm == c_norm:
        return title

    # If clean is already contained in title → avoid redundancy
    if c_norm in t_norm or t_norm in c_norm:
        return title if len(title) >= len(clean) else clean

    # Otherwise combine with separator (better for models)
    return f"{title} [SEP] {clean}"


def _detect_label_column(df: pd.DataFrame) -> tuple[str, pd.Series]:

    for col, spec in _LABEL_COLUMNS.items():
        if col in df.columns:
            log.info("  Label column detected: %s  (%s)", col, spec["desc"])
            return col, spec["transform"](df[col])
    raise ValueError(
        f"No recognised label column found. Available: {df.columns.tolist()}"
    )


def _log_class_distribution(df: pd.DataFrame, stage: str = "") -> None:

    dist   = df["label"].value_counts().sort_index()
    n_fake = dist.get(0, 0)
    n_real = dist.get(1, 0)
    ratio  = n_fake / n_real if n_real > 0 else float("inf")
    note   = ("balanced ✓" if 0.7 <= ratio <= 1.3
               else "moderate imbalance — weighted loss will compensate")
    prefix = f"[{stage}] " if stage else ""
    log.info(
        "%slabel 0 (fake): %d (%.1f%%)  |  label 1 (real): %d (%.1f%%)  |  ratio: %.2f — %s",
        prefix,
        n_fake, n_fake / len(df) * 100,
        n_real, n_real / len(df) * 100,
        ratio, note,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run() -> None:
    """Execute the full cleaning pipeline and save outputs."""

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    log.info("STEP 1: Loading raw data from %s", C.FAKEDDIT_TSV)
    if not C.FAKEDDIT_TSV.exists():
        raise FileNotFoundError(f"TSV not found: {C.FAKEDDIT_TSV}")

    df    = pd.read_csv(C.FAKEDDIT_TSV, sep="\t", low_memory=False)
    n_raw = len(df)
    log.info("  Rows: %d  |  Columns: %d", n_raw, len(df.columns))

    # ── Step 2: Map label column ──────────────────────────────────────────────
    log.info("STEP 2: Mapping label column")
    label_col, df["label"] = _detect_label_column(df)
    if label_col == "3_way_label":
        orig = df["3_way_label"].value_counts().sort_index()
        log.info("  Original 3_way_label counts:\n%s", orig.to_string())

    # ── Step 3: Select useful columns ─────────────────────────────────────────
    log.info("STEP 3: Selecting columns")
    wanted = [
        "id", "title", "clean_title", "image_url", "hasImage",
        "subreddit", "score", "num_comments", "upvote_ratio", "label",
    ]
    df = df[[c for c in wanted if c in df.columns]].copy()
    log.info("  Retained: %s", df.columns.tolist())

    # ── Step 4: Build text field ──────────────────────────────────────────────
    log.info("STEP 4: Building text field (title + clean_title)")
    df["text"] = df.apply(_build_input_text, axis=1)

    # ── Step 5: Remove empty / too-short text ─────────────────────────────────
    log.info("STEP 5: Removing empty/short text  (threshold: %d chars)", C.MIN_TEXT_LEN)
    empty_mask = df["text"].str.len() < C.MIN_TEXT_LEN
    n_empty    = empty_mask.sum()
    if n_empty > 0:
        log.info("  %d rows with empty/short text — sample:", n_empty)
        sample_cols = [c for c in ["id", "title", "clean_title", "label"] if c in df.columns]
        log.info("\n%s", df.loc[empty_mask, sample_cols].head(5).to_string())
    df = df[~empty_mask].copy()
    log.info("  Dropped %d rows. Remaining: %d", n_empty, len(df))

    # ── Step 6: Missing value audit ───────────────────────────────────────────
    log.info("STEP 6: Missing value audit")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        log.info("  No missing values in retained columns ✓")
    else:
        log.info("  Missing values:\n%s", missing.to_string())

    # ── Step 7: Duplicate removal ─────────────────────────────────────────────
    log.info("STEP 7: Removing duplicates")
    n_before   = len(df)
    exact_dups = int(df.duplicated(subset=["text", "label"]).sum())
    text_dups  = int(df.duplicated(subset=["text"]).sum())
    log.info(
        "  Exact (text+label): %d  |  Same text diff label: %d",
        exact_dups, text_dups - exact_dups,
    )
    df = df.drop_duplicates(subset=["text", "label"])
    log.info("  Dropped %d. Remaining: %d", n_before - len(df), len(df))

    # ── Step 8: Post-cleaning class distribution ──────────────────────────────
    log.info("STEP 8: Post-cleaning class distribution")
    _log_class_distribution(df, stage="post-clean")

    # ── Step 9: Optional stratified subsample ─────────────────────────────────
    log.info("STEP 9: Subsampling  (SUBSAMPLE_N=%s)", C.SUBSAMPLE_N)
    if C.SUBSAMPLE_N and len(df) > C.SUBSAMPLE_N:
        df, _ = train_test_split(
            df, train_size=C.SUBSAMPLE_N,
            stratify=df["label"], random_state=C.RANDOM_SEED,
        )
        log.info("  Subsampled to %d rows (stratified)", len(df))
    else:
        log.info("  No subsampling — using all %d rows", len(df))

    # ── Step 10: Stratified train / val / test split ──────────────────────────
    log.info(
        "STEP 10: Splitting  train=%.0f%%  val=%.0f%%  test=%.0f%%",
        (1 - C.TEST_SPLIT - C.VAL_SPLIT) * 100,
        C.VAL_SPLIT * 100,
        C.TEST_SPLIT * 100,
    )
    val_size_adjusted = C.VAL_SPLIT / (1.0 - C.TEST_SPLIT)

    train_val, test = train_test_split(
        df, test_size=C.TEST_SPLIT,
        stratify=df["label"], random_state=C.RANDOM_SEED,
    )
    train, val = train_test_split(
        train_val, test_size=val_size_adjusted,
        stratify=train_val["label"], random_state=C.RANDOM_SEED,
    )

    df["split"] = "train"
    df.loc[val.index,  "split"] = "val"
    df.loc[test.index, "split"] = "test"

    for split_name in ("train", "val", "test"):
        subset   = df[df["split"] == split_name]
        pct_real = (subset["label"] == 1).mean() * 100
        log.info(
            "  %-5s  rows: %5d  |  real: %.1f%%  fake: %.1f%%",
            split_name, len(subset), pct_real, 100 - pct_real,
        )

    # ── Step 11: Save outputs ─────────────────────────────────────────────────
    log.info("STEP 11: Saving outputs")
    df.to_parquet(C.FAKEDDIT_CLEAN, index=False)
    log.info("  Cleaned dataset  → %s", C.FAKEDDIT_CLEAN)

    anchors = (
        df.loc[(df["label"] == 1) & (df["split"] == "train"), ["id", "text"]]
        .copy()
    )
    anchors.to_parquet(C.ANCHORS_PATH, index=False)
    log.info("  Anchor set (%d real train rows)  → %s", len(anchors), C.ANCHORS_PATH)

    # ── Summary ───────────────────────────────────────────────────────────────
    n_dropped = n_raw - len(df)
    log.info("=" * 60)
    log.info("CLEANING COMPLETE")
    log.info("  Raw rows   : %d", n_raw)
    log.info("  Clean rows : %d  (dropped %d, %.1f%%)",
             len(df), n_dropped, n_dropped / n_raw * 100)
    log.info("  Output     : %s", C.FAKEDDIT_CLEAN)
    log.info("  Anchors    : %s", C.ANCHORS_PATH)
    log.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run()
