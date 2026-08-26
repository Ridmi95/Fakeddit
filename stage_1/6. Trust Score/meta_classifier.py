# RESEARCH PIPELINE REVISION 2026-07-31: experimental semantic validation batch (#10).
"""
meta_classifier.py
───────────────────
STAGE 4c (optional, EXPERIMENTAL) — learned article-level meta-classifier.

Destination: stage_1/6. Trust Score/ (same folder as trust_score.py).

WHY this exists: the pipeline's default trust_pct is a hand-designed,
fixed-weight aggregation of topic-level scores. This module instead
builds a small set of INTERPRETABLE, pipeline-derived features per
article (mean/min/max adjusted score, coverage, verified-claim ratios,
source-match rates, stance distribution, topic count — see
extract_features below) and trains a plain LogisticRegression over them.
For a dissertation, logistic regression is especially defensible: it
remains interpretable (every feature gets a signed, inspectable
coefficient), unlike a black-box ensemble.

WHY LogisticRegression specifically, not XGBoost/RandomForest/LightGBM
(all mentioned as options in the original suggestion): interpretability
was prioritised over squeezing out marginal accuracy, given this is a
dissertation evaluation chapter, not a production system — the same
reasoning already used elsewhere in this project (e.g. the ORIGINAL
choice to remove classifier.py rather than chase black-box accuracy).

USAGE (run from the command line, from inside "6. Trust Score/"):
    python meta_classifier.py --input val_soft_050.json --input another_run.json

    Trains on a stratified 80/20 split of whatever rows are passed in,
    reports accuracy/ROC-AUC/F1 on the held-out 20%, prints the fitted
    coefficients (interpretability), and saves the fitted model +
    feature order to C.META_CLASSIFIER_PATH.

IMPORTANT CAVEAT — READ BEFORE TRUSTING ANY NUMBER THIS PRINTS: every
--input file you pass in this project's setup so far only contains VAL
split rows (see each row's own "split" field). An 80/20 split of val-only
data gives you an internal sanity check that training worked and the
features carry SOME signal, but it is NOT a substitute for evaluating on
your actual held-out TEST split once you have real, uncontaminated test
pipeline output — pass those in as an additional --input (or a separate
run) once available, and re-run this script's own train/test split logic
against the correct partition (see the module docstring's own note on
this file's internal split parameter, `--test-size`, if you want to
adapt it into a proper train/val/test-aware script instead of a single
holdout split).
"""

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C

FEATURE_NAMES = [
    "mean_adjusted_score",
    "weighted_mean_score",
    "min_adjusted_score",
    "max_adjusted_score",
    "score_range",
    "verified_ratio",
    "coverage_rate",
    "n_topics",
    "n_verified",
    "google_factcheck_rate",
    "wikipedia_rate",
    "stance_refutes_ratio",
    "stance_supports_ratio",
    "stance_neutral_ratio",
]


def extract_features(topic_breakdown: list[dict], coverage_rate: float | None) -> dict:
    """
    Build one article-level feature dict from a single pipeline result
    row's topic_breakdown + coverage_rate. Returns a dict with every key
    in FEATURE_NAMES, always in the same order, so this can be dropped
    straight into a DataFrame row regardless of how many topics the
    article happened to have.

    WHY defaults of 0.5 for score-based features when there are no
    scoreable topics at all (n_topics == 0): 0.5 is this project's own
    ABSTAIN_SCORE convention — "no information" should map to the same
    neutral value the rest of the pipeline already uses for it, not an
    arbitrary 0.

    WHY google_factcheck_rate / wikipedia_rate are derived from EVIDENCE
    TEXT PREFIXES rather than a dedicated field: agent_verifier.py's
    evidence strings are already tagged by source at the point they're
    generated ("Google Fact Check verdict: ...", "Wikipedia page match: ...",
    "Wikipedia search snippet: ..." — see that file's own evidence-string
    construction) — reusing that existing convention avoids needing a new
    schema field just for this.
    """
    n_topics = len(topic_breakdown)
    if n_topics == 0:
        return {
            "mean_adjusted_score": 0.5, "weighted_mean_score": 0.5,
            "min_adjusted_score": 0.5, "max_adjusted_score": 0.5,
            "score_range": 0.0, "verified_ratio": 0.0,
            "coverage_rate": coverage_rate if coverage_rate is not None else 0.0,
            "n_topics": 0, "n_verified": 0,
            "google_factcheck_rate": 0.0, "wikipedia_rate": 0.0,
            "stance_refutes_ratio": 0.0, "stance_supports_ratio": 0.0,
            "stance_neutral_ratio": 0.0,
        }

    scored = [t for t in topic_breakdown if t.get("adjusted_score") is not None]
    adjusted = [t["adjusted_score"] for t in scored]
    weights = [t.get("weighted_score", 0.0) for t in scored]
    verified = [t for t in topic_breakdown if t.get("verified")]
    stance_counts = Counter(t.get("stance") for t in topic_breakdown if t.get("stance"))

    total_weight = sum(weights)
    weighted_mean = (
        sum(w * a for w, a in zip(weights, adjusted)) / total_weight
        if total_weight > 0 and adjusted else (statistics.mean(adjusted) if adjusted else 0.5)
    )

    n_google = sum(
        1 for t in topic_breakdown for e in t.get("evidence", [])
        if e.startswith("Google Fact Check")
    )
    n_wiki = sum(
        1 for t in topic_breakdown for e in t.get("evidence", [])
        if e.startswith("Wikipedia")
    )

    return {
        "mean_adjusted_score":   statistics.mean(adjusted) if adjusted else 0.5,
        "weighted_mean_score":   weighted_mean,
        "min_adjusted_score":    min(adjusted) if adjusted else 0.5,
        "max_adjusted_score":    max(adjusted) if adjusted else 0.5,
        "score_range":           (max(adjusted) - min(adjusted)) if adjusted else 0.0,
        "verified_ratio":        len(verified) / n_topics,
        "coverage_rate":         coverage_rate if coverage_rate is not None else 0.0,
        "n_topics":              n_topics,
        "n_verified":            len(verified),
        "google_factcheck_rate": n_google / n_topics,
        "wikipedia_rate":        n_wiki / n_topics,
        "stance_refutes_ratio":  stance_counts.get("refutes", 0) / n_topics,
        "stance_supports_ratio": stance_counts.get("supports", 0) / n_topics,
        "stance_neutral_ratio":  stance_counts.get("neutral", 0) / n_topics,
    }


def build_dataset(rows: list[dict]):
    """Turn a list of raw pipeline result rows (each with topic_breakdown,
    coverage_rate, true_label) into (X, y) — a list of feature dicts (in
    FEATURE_NAMES order) and a list of labels. Rows with no true_label are
    skipped (nothing to train/evaluate against)."""
    X, y = [], []
    for row in rows:
        if row.get("true_label") is None:
            continue
        feats = extract_features(row.get("topic_breakdown", []), row.get("coverage_rate"))
        X.append([feats[name] for name in FEATURE_NAMES])
        y.append(row["true_label"])
    return X, y


def predict_proba(model, topic_breakdown: list[dict], coverage_rate: float | None) -> float:
    """Predict P(real) for a single article's topic_breakdown, using an
    already-fitted model (see train() below, or load one via joblib.load
    against C.META_CLASSIFIER_PATH). This is the function
    hybrid_experiment.py's evidence_probability calls into (see that
    file's own WHY note)."""
    feats = extract_features(topic_breakdown, coverage_rate)
    x = [[feats[name] for name in FEATURE_NAMES]]
    return float(model.predict_proba(x)[0][1])


def train(input_paths: list[str], test_size: float = 0.20, random_state: int = 42):
    """
    Load one or more pipeline result JSON files, build features, fit a
    LogisticRegression on a stratified train/test split, print evaluation
    metrics and fitted coefficients, and save the model to
    C.META_CLASSIFIER_PATH. See this module's docstring for the important
    caveat about val-only data.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
    from sklearn.preprocessing import StandardScaler
    import joblib

    rows = []
    for p in input_paths:
        with open(p) as f:
            rows.extend(json.load(f))

    X, y = build_dataset(rows)
    print(f"Loaded {len(rows)} rows across {len(input_paths)} file(s); "
          f"{len(X)} have a true_label and were used.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_train_s, y_train)

    proba = clf.predict_proba(X_test_s)[:, 1]
    pred  = (proba >= 0.5).astype(int)

    print(f"\nHeld-out results (n={len(y_test)}, {test_size:.0%} internal split — "
          f"see module docstring's caveat on val-only data):")
    print(f"  Accuracy: {accuracy_score(y_test, pred):.4f}")
    print(f"  ROC-AUC:  {roc_auc_score(y_test, proba):.4f}")
    print(f"  F1:       {f1_score(y_test, pred):.4f}")

    print("\nFitted coefficients (standardized features — sign and "
          "magnitude are directly comparable across features):")
    for name, coef in sorted(zip(FEATURE_NAMES, clf.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"  {name:<24} {coef:+.4f}")

    C.META_CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler, "feature_names": FEATURE_NAMES},
                C.META_CLASSIFIER_PATH)
    print(f"\nSaved model to {C.META_CLASSIFIER_PATH}")

    return clf, scaler


def load_model():
    """Load a previously-trained model bundle from C.META_CLASSIFIER_PATH.
    Returns None if no model has been trained/saved yet — callers should
    degrade gracefully, same contract as every other optional feature
    here."""
    import joblib
    if not C.META_CLASSIFIER_PATH.exists():
        return None
    return joblib.load(C.META_CLASSIFIER_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the experimental meta-classifier on pipeline result JSON files."
    )
    parser.add_argument("--input", action="append", required=True,
                         help="Path to a pipeline result JSON file (repeat for multiple files)")
    parser.add_argument("--test-size", type=float, default=0.20)
    args = parser.parse_args()
    train(args.input, test_size=args.test_size)
