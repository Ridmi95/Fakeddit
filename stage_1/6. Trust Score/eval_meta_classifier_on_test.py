"""
eval_meta_classifier_on_test.py
─────────────────────────────────
Trains the meta-classifier on the FULL val-split pipeline output (no
internal 80/20 split of val itself — every val row is used for fitting,
since a genuinely separate test file is available), then evaluates the
fitted model against the real, untouched test-split file.

WHY this exists as a separate script rather than reusing meta_classifier.py
--input directly: meta_classifier.py's train() always does its own
internal train_test_split of whatever --input file(s) you give it. When
you pass a VAL file, that internal split tests on held-out VAL rows, not
TEST rows — exactly the caveat meta_classifier.py's own docstring flags.
This script fixes that: fit on 100% of val, evaluate on 100% of test —
the correct, leak-free evaluation this project's own methodology
requires (train/val for fitting, test only for the final reported
number).

Usage:
    python eval_meta_classifier_on_test.py \
        --val-input "results/genre_split_val.json" \
        --test-input "results/genre_split_default.json"
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from meta_classifier import extract_features, FEATURE_NAMES  # reuse existing feature logic


def build_dataset(rows: list[dict]):
    X, y = [], []
    for row in rows:
        if row.get("true_label") is None:
            continue
        feats = extract_features(row.get("topic_breakdown", []), row.get("coverage_rate"))
        X.append([feats[name] for name in FEATURE_NAMES])
        y.append(row["true_label"])
    return X, y


def run(val_input: str, test_input: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score
    from sklearn.preprocessing import StandardScaler
    import joblib

    with open(val_input) as f:
        val_rows = json.load(f)
    with open(test_input) as f:
        test_rows = json.load(f)

    X_val, y_val = build_dataset(val_rows)
    X_test, y_test = build_dataset(test_rows)

    print(f"Val rows used for training:   {len(X_val)} (from {val_input})")
    print(f"Test rows used for evaluation: {len(X_test)} (from {test_input}, GENUINELY held out)")

    if len(X_val) < 50:
        print(
            f"\nWARNING: only {len(X_val)} val rows available. If this is "
            f"lower than expected, re-run run_pipeline.py --dataset --split val "
            f"with an explicit --n covering your FULL val split, not the "
            f"default --n 500."
        )

    scaler = StandardScaler()
    X_val_s = scaler.fit_transform(X_val)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_val_s, y_val)

    proba = clf.predict_proba(X_test_s)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print(f"\n{'='*60}")
    print(f"  GENUINELY HELD-OUT TEST RESULTS (n={len(y_test)})")
    print(f"  Trained on val, evaluated on test — no leakage")
    print(f"{'-'*60}")
    print(f"  Accuracy:  {accuracy_score(y_test, pred):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_test, proba):.4f}")
    print(f"  F1 macro:  {f1_score(y_test, pred, average='macro'):.4f}")
    print(f"  Precision: {precision_score(y_test, pred, average='macro'):.4f}")
    print(f"  Recall:    {recall_score(y_test, pred, average='macro'):.4f}")
    print(f"{'='*60}")

    print("\nFitted coefficients (standardized, sorted by |magnitude|):")
    for name, coef in sorted(zip(FEATURE_NAMES, clf.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"  {name:<24} {coef:+.4f}")

    result = {
        "val_input": val_input, "test_input": test_input,
        "n_val": len(X_val), "n_test": len(X_test),
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "f1_macro": round(f1_score(y_test, pred, average="macro"), 4),
        "coefficients": dict(zip(FEATURE_NAMES, clf.coef_[0].tolist())),
    }
    out_path = Path(test_input).parent / "meta_classifier_test_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-input", required=True)
    parser.add_argument("--test-input", required=True)
    args = parser.parse_args()
    run(args.val_input, args.test_input)
