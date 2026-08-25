import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score

N_BOOTSTRAP = 5000
RANDOM_SEED = 42

sys.path.insert(0, str(Path(__file__).parent))
try:
    from evaluate import GENRE_DRIVEN_SUBREDDITS
except ImportError as e:
    raise ImportError(
        "Could not import GENRE_DRIVEN_SUBREDDITS from evaluate.py. "
        "This script must live in the same folder as evaluate.py (the "
        "'9. Evaluate' folder) so the two scripts share one canonical "
        "subreddit list instead of risking a second, driftable copy."
    ) from e


def bootstrap_metric(y_true, scores, metric_fn, n_boot=N_BOOTSTRAP,
                      needs_two_class=True, abstain_threshold=0.5, seed=RANDOM_SEED):

    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    n = len(y_true)

    def _decided_classes(yb, sb):
        if not needs_two_class:
            return set(yb)  # class count irrelevant; any non-empty set passes
        decided_mask = sb != abstain_threshold
        return set(yb[decided_mask])

    if needs_two_class and len(_decided_classes(y_true, scores)) < 2:
        return {"point": None, "ci_lower": None, "ci_upper": None,
                "n": n, "n_valid_boots": 0, "note": "single class -- metric undefined"}

    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, sb = y_true[idx], scores[idx]
        if needs_two_class and len(_decided_classes(yb, sb)) < 2:
            continue
        vals.append(metric_fn(yb, sb))
    vals = np.array(vals)

    point = metric_fn(y_true, scores)
    return {
        "point": round(float(point), 4),
        "ci_lower": round(float(np.percentile(vals, 2.5)), 4) if len(vals) else None,
        "ci_upper": round(float(np.percentile(vals, 97.5)), 4) if len(vals) else None,
        "n": n,
        "n_valid_boots": len(vals),
    }


def auc_fn(y, s, threshold=0.5):

    y = np.asarray(y)
    s = np.asarray(s)
    decided = s != threshold
    return roc_auc_score(y[decided], s[decided])


def acc_fn(y, s, threshold=0.5):
    y = np.asarray(y)
    s = np.asarray(s)
    decided = s != threshold
    if not decided.any():
        return np.nan
    pred = (s[decided] > threshold).astype(int)
    return accuracy_score(y[decided], pred)


def run(parquet_path: str, input_paths: list[str]):
    df = pd.read_parquet(parquet_path)
    if "id" not in df.columns or "subreddit" not in df.columns:
        raise ValueError(
            f"{parquet_path} must contain 'id' and 'subreddit' columns. "
            f"Found: {df.columns.tolist()}"
        )
    subreddit_by_id = dict(zip(df["id"], df["subreddit"]))

    all_results = {}

    for path in input_paths:
        cfg_name = Path(path).stem
        with open(path) as f:
            rows = json.load(f)

        rdf = pd.DataFrame(rows)
        for col in ("row_id", "true_label", "trust_pct"):
            if col not in rdf.columns:
                raise ValueError(f"{path} is missing required column '{col}'")

        rdf["subreddit"] = rdf["row_id"].map(subreddit_by_id)
        n_unmatched = rdf["subreddit"].isna().sum()
        if n_unmatched:
            print(f"WARNING [{cfg_name}]: {n_unmatched} rows had no matching "
                  f"subreddit in {parquet_path} (row_id not found).")

        rdf["score"] = rdf["trust_pct"].apply(lambda x: x / 100.0 if pd.notna(x) else 0.5)
        rdf["is_genre"] = rdf["subreddit"].isin(GENRE_DRIVEN_SUBREDDITS)

        genre = rdf[rdf["is_genre"]]
        other = rdf[~rdf["is_genre"]]

        if len(other) == 0 or (other["true_label"].nunique() < 2):
            print(f"WARNING [{cfg_name}]: 'everything_else' group is empty or "
                  f"single-class (n={len(other)}). If this is unexpected, check "
                  f"whether GENRE_DRIVEN_SUBREDDITS in evaluate.py has changed.")

        acc_needs_two_class = False  # accuracy is always computable given >=1 decided row

        cfg_result = {
            "genre_driven": {
                "n": len(genre),
                "label_composition": genre["true_label"].value_counts().to_dict(),
                "auc": bootstrap_metric(genre["true_label"], genre["score"], auc_fn),
                "accuracy": bootstrap_metric(genre["true_label"], genre["score"], acc_fn,
                                              needs_two_class=acc_needs_two_class),
            },
            "everything_else": {
                "n": len(other),
                "label_composition": other["true_label"].value_counts().to_dict(),
                "auc": bootstrap_metric(other["true_label"], other["score"], auc_fn),
                "accuracy": bootstrap_metric(other["true_label"], other["score"], acc_fn,
                                              needs_two_class=acc_needs_two_class),
            },
        }
        all_results[cfg_name] = cfg_result

        print(f"\n{'='*70}\n{cfg_name.upper()}\n{'='*70}")
        for group_name in ("genre_driven", "everything_else"):
            g = cfg_result[group_name]
            print(f"\n{group_name} (n={g['n']}, labels={g['label_composition']}):")
            if g["auc"]["point"] is not None:
                print(f"  AUC      = {g['auc']['point']}  "
                      f"95% CI [{g['auc']['ci_lower']}, {g['auc']['ci_upper']}]")
            else:
                print(f"  AUC      = UNDEFINED ({g['auc'].get('note', 'n/a')})")
            print(f"  Accuracy (decided only) = {g['accuracy']['point']}  "
                  f"95% CI [{g['accuracy']['ci_lower']}, {g['accuracy']['ci_upper']}]")

    out_path = Path("bootstrap_ci_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n\nSaved: {out_path.resolve()}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True,
                         help="Path to fakeddit_clean.parquet (must have 'id' and 'subreddit' columns)")
    parser.add_argument("--input", nargs="+", required=True,
                         help="One or more raw pipeline batch JSON files (e.g. genre_split_default.json)")
    args = parser.parse_args()
    run(args.parquet, args.input)
