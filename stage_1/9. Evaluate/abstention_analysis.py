import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def load_and_prepare(path: str, threshold: float = 0.5) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        required = {"true_label", "score", "pred"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path} must contain columns: {required}")
    else:
        with open(path) as f:
            rows = json.load(f)
        df = pd.DataFrame(rows)
        for col in ("trust_pct", "true_label"):
            if col not in df.columns:
                raise ValueError(f"{path} is missing required column '{col}'")
        df["score"] = df["trust_pct"].apply(lambda x: x / 100.0 if pd.notna(x) else 0.5)
        df["pred"] = (df["score"] >= threshold).astype(int)

    df["abstained"] = (df["score"] == threshold)
    return df


def compute_metrics(sub: pd.DataFrame, label: str) -> dict:
    if sub["true_label"].nunique() > 1:
        auc = roc_auc_score(sub["true_label"], sub["score"])
    else:
        auc = None
    acc = accuracy_score(sub["true_label"], sub["pred"])
    f1 = f1_score(sub["true_label"], sub["pred"], average="macro", zero_division=0)
    prec = precision_score(sub["true_label"], sub["pred"], average="macro", zero_division=0)
    rec = recall_score(sub["true_label"], sub["pred"], average="macro", zero_division=0)

    print(f"\n{label} (n={len(sub)}):")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  F1(macro): {f1:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  ROC-AUC:   {auc:.4f}" if auc is not None else "  ROC-AUC:   undefined (single class)")

    return {"n": len(sub), "accuracy": round(acc, 4), "f1_macro": round(f1, 4),
            "precision_macro": round(prec, 4), "recall_macro": round(rec, 4),
            "roc_auc": round(auc, 4) if auc is not None else None}


def run(input_path: str, threshold: float = 0.5):
    df = load_and_prepare(input_path, threshold=threshold)
    n_total = len(df)
    n_abstain = int(df["abstained"].sum())
    n_decided = n_total - n_abstain

    print(f"Loaded {n_total} rows from {input_path}")
    print(f"\n{'='*70}")
    print(f"ABSTENTION RATE")
    print(f"{'='*70}")
    print(f"Abstained (score == {threshold}): {n_abstain} ({100*n_abstain/n_total:.1f}%)")
    print(f"Decided   (score != {threshold}): {n_decided} ({100*n_decided/n_total:.1f}%)")

    abstained_sub = df[df["abstained"]]
    print(f"\nAbstained rows -- true label breakdown:")
    print(abstained_sub["true_label"].value_counts().to_string())

    print(f"\n{'='*70}")
    print(f"ALL ARTICLES (abstains included)")
    print(f"{'='*70}")
    m_all = compute_metrics(df, "All articles")

    print(f"\n{'='*70}")
    print(f"DECIDED ARTICLES ONLY (abstains excluded)")
    print(f"{'='*70}")
    m_decided = compute_metrics(df[~df["abstained"]], "Decided only")

    print(f"\n{'='*70}")
    print(f"ABSTAINED ARTICLES ONLY")
    print(f"{'='*70}")
    if len(abstained_sub) > 0:
        acc_abstain = accuracy_score(abstained_sub["true_label"], abstained_sub["pred"])
        print(f"n={len(abstained_sub)}")
        print(f"All predicted 'real': {(abstained_sub['pred']==1).all()}")
        print(f"Accuracy on abstained subset (driven purely by label composition, "
              f"not genuine verification): {acc_abstain:.4f}")

    result = {
        "n_total": n_total, "n_abstained": n_abstain, "n_decided": n_decided,
        "abstain_rate": round(n_abstain / n_total, 4),
        "all_articles": m_all,
        "decided_only": m_decided,
    }
    out_path = Path(input_path).with_suffix("").name + "_abstention_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True,
                         help="Raw pipeline batch JSON, or a per-row CSV from coverage_performance_analysis.py")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    run(args.input, threshold=args.threshold)
