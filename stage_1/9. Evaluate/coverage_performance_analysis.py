import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score


def load_and_prepare(path: str, threshold: float = 0.5) -> pd.DataFrame:
    with open(path) as f:
        rows = json.load(f)
    df = pd.DataFrame(rows)

    for col in ("trust_pct", "coverage_rate", "true_label"):
        if col not in df.columns:
            raise ValueError(f"{path} is missing required column '{col}'")

    # trust_pct -> 0-1 score; missing (no checkable topics) -> abstain 0.5
    df["score"] = df["trust_pct"].apply(lambda x: x / 100.0 if pd.notna(x) else 0.5)

    # Three-way split, matching evaluate.py's _binary_metrics:
    # score == threshold -> abstain (kept separate, excluded from accuracy)
    # score > threshold  -> predicted real (1)
    # score < threshold  -> predicted fake (0)
    df["abstain"] = df["score"] == threshold
    df["decided"] = ~df["abstain"]
    df["pred"] = np.where(df["score"] > threshold, 1,
                  np.where(df["score"] < threshold, 0, np.nan))
    df["correct"] = np.where(df["decided"], (df["pred"] == df["true_label"]).astype(float), np.nan)

    df["coverage_rate"] = df["coverage_rate"].fillna(0.0)
    df["covered"] = df["coverage_rate"] > 0

    return df


def _group_stats(sub: pd.DataFrame) -> dict:
    """Decided-only accuracy/pred-real stats for a subgroup, plus abstain rate."""
    n = len(sub)
    decided = sub[sub["decided"]]
    n_decided = len(decided)
    n_abstained = n - n_decided
    acc = accuracy_score(decided["true_label"], decided["pred"]) if n_decided else float("nan")
    pct_pred_real = 100 * decided["pred"].mean() if n_decided else float("nan")
    return {
        "n": n,
        "n_decided": n_decided,
        "n_abstained": n_abstained,
        "abstain_rate": 100 * n_abstained / n if n else float("nan"),
        "accuracy": acc,
        "pct_pred_real": pct_pred_real,
        "mean_score": sub["score"].mean(),
    }


def table_covered_vs_uncovered(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("TABLE 1: Covered vs. uncovered articles (decided rows only for accuracy)")
    print("=" * 70)
    for label, mask in [("Covered (coverage_rate > 0)", df["covered"]),
                         ("Uncovered (coverage_rate = 0)", ~df["covered"])]:
        s = _group_stats(df[mask])
        print(f"{label:32s} n={s['n']:5d} ({100*s['n']/len(df):4.1f}%)  "
              f"n_decided={s['n_decided']:5d}  abstain_rate={s['abstain_rate']:4.1f}%  "
              f"accuracy(decided)={s['accuracy']:.4f}  mean_score={s['mean_score']:.3f}  "
              f"%pred_real(decided)={s['pct_pred_real']:.1f}%")


def table_by_true_label(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("TABLE 2: Coverage and accuracy, stratified by true label (decided rows only)")
    print("=" * 70)
    for label, mask in [("Fake (true_label=0)", df["true_label"] == 0),
                         ("Real (true_label=1)", df["true_label"] == 1)]:
        sub = df[mask]
        s_all = _group_stats(sub)
        print(f"\n{label} (n={len(sub)}):")
        print(f"  Mean coverage_rate: {sub['coverage_rate'].mean():.4f}")
        print(f"  %% with coverage_rate == 0: {100*(sub['coverage_rate']==0).mean():.1f}%")
        print(f"  Abstain rate: {s_all['abstain_rate']:.1f}%  (n_decided={s_all['n_decided']})")
        print(f"  Overall accuracy (decided only): {s_all['accuracy']:.4f}")
        for c_label, c_mask in [("  covered  ", sub["covered"]), ("  uncovered", ~sub["covered"])]:
            s2 = _group_stats(sub[c_mask])
            if s2["n"] == 0:
                print(f"{c_label}: n=0")
                continue
            print(f"{c_label}: n={s2['n']:4d}  n_decided={s2['n_decided']:4d}  "
                  f"abstain_rate={s2['abstain_rate']:4.1f}%  "
                  f"accuracy(decided)={s2['accuracy']:.4f}  %pred_real(decided)={s2['pct_pred_real']:.1f}%")


def table_coverage_bins(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("TABLE 3: Accuracy across coverage-rate bins (decided rows only)")
    print("=" * 70)
    bins = [-0.01, 0.0, 0.25, 0.5, 0.75, 1.0]
    bin_labels = ["0.0 (none)", "0.01-0.25", "0.26-0.5", "0.51-0.75", "0.76-1.0"]
    df["cov_bin"] = pd.cut(df["coverage_rate"], bins=bins, labels=bin_labels)

    for b in bin_labels:
        sub = df[df["cov_bin"] == b]
        if len(sub) == 0:
            continue
        s = _group_stats(sub)
        pct_real_true = 100 * sub["true_label"].mean()
        print(f"coverage={b:12s} n={s['n']:5d}  n_decided={s['n_decided']:5d}  "
              f"abstain_rate={s['abstain_rate']:4.1f}%  accuracy(decided)={s['accuracy']:.4f}  "
              f"%%true_real={pct_real_true:.1f}%  mean_score={s['mean_score']:.3f}")


def coverage_as_standalone_predictor(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("TABLE 4: coverage_rate alone as a predictor of true_label")
    print("=" * 70)
    corr = df["score"].corr(df["coverage_rate"])
    print(f"Correlation(score, coverage_rate): {corr:.4f}")
    if df["true_label"].nunique() > 1:
        auc_cov = roc_auc_score(df["true_label"], df["coverage_rate"])
        print(f"ROC-AUC using coverage_rate ALONE as the predictor: {auc_cov:.4f}")
        print("(Compare this to the full pipeline's own ROC-AUC to see whether "
              "coverage alone carries more or less label-relevant signal than "
              "the pipeline's actual verification output.)")
    else:
        print("Only one class present -- AUC undefined.")


def run(input_path: str, threshold: float = 0.5):
    df = load_and_prepare(input_path, threshold=threshold)
    print(f"Loaded {len(df)} rows from {input_path}")

    table_covered_vs_uncovered(df)
    table_by_true_label(df)
    table_coverage_bins(df)
    coverage_as_standalone_predictor(df)

    out_cols = ["row_id", "true_label", "score", "pred", "abstain", "decided",
                "correct", "coverage_rate", "covered"]
    out_path = Path(input_path).with_suffix("").name + "_coverage_analysis.csv"
    present_cols = [c for c in out_cols if c in df.columns or c in
                    ("score", "pred", "abstain", "decided", "correct", "coverage_rate", "covered")]
    df[present_cols].to_csv(out_path, index=False)
    print(f"\nSaved per-row detail: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True,
                         help="Raw pipeline batch JSON file (e.g. genre_split_default.json)")
    parser.add_argument("--threshold", type=float, default=0.5,
                         help="Decision threshold (default 0.5, matching evaluate.py)")
    args = parser.parse_args()
    run(args.input, threshold=args.threshold)
