import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)

STAGE_1_ROOT = Path(__file__).parent.parent


def _find_stage_folder(root: Path, name_suffix: str) -> Path:
    matches = [p for p in root.iterdir() if p.is_dir() and p.name.endswith(name_suffix)]
    if not matches:
        raise FileNotFoundError(
            f"No stage folder ending in '{name_suffix}' found under {root}. "
            f"Available folders: {[p.name for p in root.iterdir() if p.is_dir()]}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple stage folders match '{name_suffix}': {[p.name for p in matches]}. "
            f"Resolve the naming collision before running evaluate.py."
        )
    return matches[0]


sys.path.insert(0, str(STAGE_1_ROOT / "config"))
sys.path.insert(0, str(_find_stage_folder(STAGE_1_ROOT, "Run Pipeline")))

import config as C
from run_pipeline import run as run_pipeline_once
from eval_plots import generate_all_plots

RESULTS_DIR = _find_stage_folder(STAGE_1_ROOT, "Evaluate") / "results"

GENRE_DRIVEN_SUBREDDITS = {
    "psbattle_artwork", "mildlyinteresting", "nottheonion", "photoshopbattles",
    "pareidolia", "upliftingnews", "fakehistoryporn", "fakealbumcovers",
    "misleadingthumbnails", "subredditsimulator", "propagandaposters",
    "confusing_perspective", "pic", "neutralnews", "savedyouaclick",
}


def _load_test_split(n: int, seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    df = pd.read_parquet(C.FAKEDDIT_CLEAN)
    if "split" not in df.columns:
        raise ValueError(f"No 'split' column found in {C.FAKEDDIT_CLEAN}. Re-run clean_fakeddit.py.")
    test_df = df[df["split"] == "test"].copy()

    n = min(n, len(test_df))
    if n >= len(test_df):
        return test_df

    from sklearn.model_selection import train_test_split
    sample, _ = train_test_split(
        test_df, train_size=n, stratify=test_df["label"], random_state=seed,
    )
    return sample


def _load_literature_metrics(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create a JSON file with the metrics reported "
            f"in the paper you're comparing against (see this file's module "
            f"docstring for the expected shape)."
        )
    with open(path) as f:
        data = json.load(f)
    return data


def _load_all_literature(paths: list[str]) -> list[dict]:
    return [_load_literature_metrics(Path(p)) for p in paths]


def _pipeline_scores(
    test_df: pd.DataFrame,
    temperature: float = 1.0,
    unverified_handling: str = C.UNVERIFIED_HANDLING,
    aggregation_mode: str = C.AGGREGATION_MODE,
) -> tuple[np.ndarray, np.ndarray]:
    trust_scores  = []
    covered_flags = []

    for text in test_df["text"]:
        result = run_pipeline_once(
            text, verbose=False,
            unverified_handling=unverified_handling,
            aggregation_mode=aggregation_mode,
        )
        if result["trust_pct"] is None:
            trust_scores.append(0.5)
            covered_flags.append(False)
            continue

        p = result["trust_pct"] / 100.0
        if temperature != 1.0:
            eps    = 1e-6
            p_clip = min(max(p, eps), 1 - eps)
            logit  = np.log(p_clip / (1 - p_clip))
            p      = float(1 / (1 + np.exp(-logit / temperature)))

        trust_scores.append(p)
        covered_flags.append(result["coverage_rate"] > 0)

    return np.array(trust_scores), np.array(covered_flags)


def _scores_from_input_file(
    path: Path, temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    with open(path) as f:
        rows = json.load(f)

    trust_scores, covered_flags, y_true, row_ids = [], [], [], []
    for row in rows:
        if row.get("true_label") is None:
            continue   # nothing to score this row against

        if row.get("trust_pct") is None:
            trust_scores.append(0.5)
            covered_flags.append(False)
        else:
            p = row["trust_pct"] / 100.0
            if temperature != 1.0:
                eps    = 1e-6
                p_clip = min(max(p, eps), 1 - eps)
                logit  = np.log(p_clip / (1 - p_clip))
                p      = float(1 / (1 + np.exp(-logit / temperature)))
            trust_scores.append(p)
            covered_flags.append((row.get("coverage_rate") or 0) > 0)

        y_true.append(row["true_label"])
        row_ids.append(row.get("row_id"))

    return np.array(trust_scores), np.array(covered_flags), np.array(y_true), row_ids


def _binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    abstain_mask = (scores == threshold)
    decided_mask = ~abstain_mask

    y_true_decided = y_true[decided_mask]
    scores_decided = scores[decided_mask]
    # score > threshold -> real (1); score < threshold -> fake (0)
    y_pred_decided = np.where(scores_decided > threshold, 1, 0)

    auc = (
        roc_auc_score(y_true_decided, scores_decided)
        if decided_mask.any() and len(set(y_true_decided)) > 1 else None
    )

    return {
        "accuracy":        round(accuracy_score(y_true_decided, y_pred_decided), 4) if decided_mask.any() else None,
        "f1_macro":        round(f1_score(y_true_decided, y_pred_decided, average="macro", zero_division=0), 4) if decided_mask.any() else None,
        "precision_macro": round(precision_score(y_true_decided, y_pred_decided, average="macro", zero_division=0), 4) if decided_mask.any() else None,
        "recall_macro":    round(recall_score(y_true_decided, y_pred_decided, average="macro", zero_division=0), 4) if decided_mask.any() else None,
        "roc_auc":         round(auc, 4) if auc is not None else None,
        "n_abstained":     int(abstain_mask.sum()),
        "n_decided":       int(decided_mask.sum()),
        "abstain_rate":    round(float(abstain_mask.mean()), 4) if len(scores) > 0 else None,
    }


def find_optimal_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict:
    from sklearn.metrics import roc_curve

    abstain_mask = (scores == 0.5)
    decided_mask = ~abstain_mask
    y_true_d = y_true[decided_mask]
    scores_d = scores[decided_mask]

    if len(set(y_true_d)) < 2:
        return {"error": "Only one class present among decided rows — cannot compute ROC curve."}

    fpr, tpr, thresholds = roc_curve(y_true_d, scores_d)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))
    best_threshold = float(thresholds[best_idx])
    best_tpr, best_fpr, best_j = float(tpr[best_idx]), float(fpr[best_idx]), float(youden_j[best_idx])

    DEGENERATE_MARGIN = 0.10
    is_degenerate = (
        (best_tpr > 1 - DEGENERATE_MARGIN and best_fpr > 1 - DEGENERATE_MARGIN) or
        (best_tpr < DEGENERATE_MARGIN and best_fpr < DEGENERATE_MARGIN)
    )

    default_metrics = _binary_metrics(y_true, scores, 0.5)
    optimal_metrics = _binary_metrics(y_true, scores, best_threshold)

    return {
        "optimal_threshold": round(best_threshold, 4),
        "youden_j": round(best_j, 4),
        "tpr_at_optimal": round(best_tpr, 4),
        "fpr_at_optimal": round(best_fpr, 4),
        "is_degenerate": is_degenerate,
        "degenerate_warning": (
            "Optimal threshold predicts nearly all rows as one class "
            "(TPR and FPR both near 1.0 or both near 0.0) — this exploits "
            "class imbalance rather than reflecting genuine discrimination. "
            "Any accuracy gain at this threshold should NOT be reported as "
            "a real improvement." if is_degenerate else None
        ),
        "metrics_at_default_0.5": default_metrics,
        "metrics_at_optimal_threshold": optimal_metrics,
    }



def run(n: int, threshold: float, use_calibration: bool, literature_files: list[str] = None,
        show_genre_split: bool = True, make_plots: bool = True,
        input_file: str = None,
        unverified_handling: str = C.UNVERIFIED_HANDLING,
        find_optimal: bool = False,
        aggregation_mode: str = C.AGGREGATION_MODE) -> dict:
    literature_files = literature_files or []

    temperature = 1.0
    if use_calibration:
        temp_path = RESULTS_DIR / "calibrated_temperature.json"
        if not temp_path.exists():
            raise FileNotFoundError(
                f"--calibrated requested but {temp_path} not found. Run calibration.py first."
            )
        with open(temp_path) as f:
            temperature = json.load(f)["temperature"]

    if input_file:
        in_path = Path(input_file)
        if not in_path.exists():
            raise FileNotFoundError(f"--input file not found: {in_path}")
        print(f"Evaluating from existing file: {in_path} (no pipeline calls — reading stored results)")
        print(f"Results folder: {RESULTS_DIR}")
        pipe_scores, pipe_covered, y_true, row_ids = _scores_from_input_file(in_path, temperature=temperature)
        n_rows = len(y_true)
        test_df = None
        if show_genre_split:
            full_df = pd.read_parquet(C.FAKEDDIT_CLEAN)
            if "subreddit" in full_df.columns and "id" in full_df.columns:
                subreddit_by_id = dict(zip(full_df["id"], full_df["subreddit"]))
                group_by_id = (
                    dict(zip(full_df["id"], full_df["group"]))
                    if "group" in full_df.columns else {}
                )
                test_df = pd.DataFrame({
                    "subreddit": [subreddit_by_id.get(rid) for rid in row_ids],
                    "group":     [group_by_id.get(rid) for rid in row_ids],
                })
    else:
        test_df = _load_test_split(n)
        y_true  = test_df["label"].to_numpy()
        n_rows  = len(test_df)
        print(f"Evaluating on {n_rows} test rows (threshold={threshold}) ...")
        print(f"Results folder: {RESULTS_DIR}")
        print("Running full 4-stage pipeline ...")
        pipe_scores, pipe_covered = _pipeline_scores(
            test_df, temperature=temperature,
            unverified_handling=unverified_handling,
            aggregation_mode=aggregation_mode,
        )

    pipe_metrics = _binary_metrics(y_true, pipe_scores, threshold)
    pipe_metrics["coverage_rate"] = round(float(pipe_covered.mean()), 4)

    threshold_optimization = None
    if find_optimal:
        threshold_optimization = find_optimal_threshold(y_true, pipe_scores)
        print(f"\n{'='*70}")
        print("  Threshold optimization (Youden's J on decided rows)")
        if "error" in threshold_optimization:
            print(f"  {threshold_optimization['error']}")
        else:
            print(f"  Optimal threshold: {threshold_optimization['optimal_threshold']}")
            print(f"  Youden's J:        {threshold_optimization['youden_j']}")
            print(f"  TPR / FPR at optimum: {threshold_optimization['tpr_at_optimal']} / "
                  f"{threshold_optimization['fpr_at_optimal']}")
            if threshold_optimization["is_degenerate"]:
                print(f"\n  \u26a0  {threshold_optimization['degenerate_warning']}")
            print(f"  accuracy @ 0.5:      {threshold_optimization['metrics_at_default_0.5']['accuracy']}")
            print(f"  accuracy @ optimal:  {threshold_optimization['metrics_at_optimal_threshold']['accuracy']}")
        print(f"{'='*70}")

    if not pipe_covered.any():
        print(
            "\nWARNING: coverage_rate is 0 for every row — Stage 3/4 are "
            "returning no verified evidence for any topic (check API keys "
            "/ connectivity). Pipeline metrics above are NOT yet meaningful."
        )

    genre_metrics = None
    other_metrics = None
    content_metrics = None

    if show_genre_split and test_df is not None and "group" in test_df.columns and test_df["group"].notna().any():
        is_genre   = (test_df["group"] == "genre_driven").to_numpy()
        is_content = (test_df["group"] == "content_based_real_only").to_numpy()

        if is_genre.any():
            genre_metrics = _binary_metrics(y_true[is_genre], pipe_scores[is_genre], threshold)
            genre_metrics["n_rows"] = int(is_genre.sum())
        if is_content.any():
            content_metrics = _binary_metrics(y_true[is_content], pipe_scores[is_content], threshold)
            content_metrics["n_rows"] = int(is_content.sum())
            content_metrics["note"] = (
                "content_based_real_only is single-class (all real-labelled "
                "in this dataset — see project methodology); roc_auc is "
                "undefined and reported as null. accuracy/recall reflect "
                "the pipeline's real-content recognition rate only, not a "
                "genuine real-vs-fake discrimination measure."
            )
        if not (is_genre.any() and is_content.any()):
            print(
                "\n(Note: the explicit 'group' column is present, but this "
                "sample only contains one of the two groups.)"
            )

    elif show_genre_split and test_df is not None and "subreddit" in test_df.columns:
        is_genre = test_df["subreddit"].isin(GENRE_DRIVEN_SUBREDDITS).to_numpy()

        if is_genre.any() and (~is_genre).any():
            genre_metrics = _binary_metrics(y_true[is_genre], pipe_scores[is_genre], threshold)
            other_metrics = _binary_metrics(y_true[~is_genre], pipe_scores[~is_genre], threshold)
            genre_metrics["n_rows"] = int(is_genre.sum())
            other_metrics["n_rows"] = int((~is_genre).sum())
        else:
            print(
                "\n(Skipping genre-split breakdown — this sample doesn't "
                "contain both genre-driven and non-genre-driven rows.)"
            )
    elif show_genre_split:
        print(
            "\n(Skipping genre-split breakdown — no 'subreddit' column "
            "found in the cleaned dataset.)"
        )

    literature_metrics_list = _load_all_literature(literature_files) if literature_files else []

    plot_paths = []
    if make_plots:
        plot_paths = generate_all_plots(
            pipe_scores, y_true, pipe_covered, threshold,
            genre_metrics, other_metrics, RESULTS_DIR,
        )

    comparison = {
        "n_rows":            n_rows,
        "threshold":         threshold,
        "calibrated":        use_calibration,
        "unverified_handling":  unverified_handling,
        "aggregation_mode":     aggregation_mode,
        "threshold_optimization": threshold_optimization,  # None unless --find-optimal-threshold passed
        "input_file":        str(input_file) if input_file else None,
        "literature":        literature_metrics_list,   # [] if none supplied
        "full_pipeline":     pipe_metrics,
        "genre_driven_subset":  genre_metrics,    # None if unavailable/skipped
        "non_genre_subset":     other_metrics,    # None unless the subreddit-matching fallback path ran
        "content_based_subset": content_metrics,  # None unless the explicit 'group' column path ran
        "plots":             [str(p) for p in plot_paths],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "evaluate_comparison.json"
    with open(out_path, "w") as f:
        json.dump(comparison, f, indent=2)

    col_width = 16

    print(f"\n{'='*70}")
    print("  Full Pipeline Metrics")
    print(f"  {'-'*40}")
    for metric in C.METRICS:
        print(f"  {metric:<20}{str(pipe_metrics.get(metric, 'n/a'))}")
    print(f"  {'coverage_rate':<20}{str(pipe_metrics['coverage_rate'])}")
    print(f"{'='*70}")

    # Literature comparison table is now OPTIONAL — only printed if the
    # user actually supplied --literature-file paths.
    if literature_metrics_list:
        labels = [f"Lit {i+1}" for i in range(len(literature_metrics_list))]

        print(f"\n{'='*70}")
        print("  Baselines compared:")
        for lbl, lm in zip(labels, literature_metrics_list):
            print(f"    {lbl}: {lm.get('source', '(no source given)')}")

        table_width = 20 + col_width * (1 + len(labels))
        print(f"  {'-'*table_width}")
        header = f"  {'Metric':<20}{'Full Pipeline':<{col_width}}"
        header += "".join(f"{lbl:<{col_width}}" for lbl in labels)
        print(header)
        print(f"  {'-'*table_width}")

        for metric in C.METRICS:
            row = f"  {metric:<20}{str(pipe_metrics.get(metric, 'n/a')):<{col_width}}"
            row += "".join(f"{str(lm.get(metric, 'n/a')):<{col_width}}" for lm in literature_metrics_list)
            print(row)

        coverage_row = f"  {'coverage_rate':<20}{str(pipe_metrics['coverage_rate']):<{col_width}}"
        coverage_row += "".join(f"{'n/a':<{col_width}}" for _ in labels)
        print(coverage_row)
        print(f"{'='*70}")

    if genre_metrics is not None and other_metrics is not None:
        print(f"\n{'='*70}")
        print(f"  Genre-split diagnostic (see project docs for GENRE_DRIVEN_SUBREDDITS)")
        print(f"  {'Metric':<20}{'Genre-driven':<18}{'Everything else':<18}")
        print(f"  {'-'*56}")
        for metric in C.METRICS:
            gv = genre_metrics.get(metric, "n/a")
            ov = other_metrics.get(metric, "n/a")
            print(f"  {metric:<20}{str(gv):<18}{str(ov):<18}")
        print(f"  {'n_rows':<20}{genre_metrics['n_rows']:<18}{other_metrics['n_rows']:<18}")
        print(f"{'='*70}")

    if genre_metrics is not None and content_metrics is not None:
        print(f"\n{'='*70}")
        print(f"  Genre-driven vs. content-based-real-only diagnostic (explicit 'group' column)")
        print(f"  {'Metric':<20}{'Genre-driven':<18}{'Content-based (real-only)':<28}")
        print(f"  {'-'*66}")
        for metric in C.METRICS:
            gv = genre_metrics.get(metric, "n/a")
            cv = content_metrics.get(metric, "n/a")
            print(f"  {metric:<20}{str(gv):<18}{str(cv):<28}")
        print(f"  {'n_rows':<20}{genre_metrics['n_rows']:<18}{content_metrics['n_rows']:<28}")
        print(f"  Note: {content_metrics.get('note', '')}")
        print(f"{'='*70}")

    print(f"Saved comparison to {out_path}")
    if plot_paths:
        print(f"\nSaved {len(plot_paths)} plots to {RESULTS_DIR}:")
        for p in plot_paths:
            print(f"  {p}")

    return comparison


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the full 4-stage pipeline's own metrics (literature comparison optional)"
    )
    parser.add_argument("--input", type=str, default=None,
                        help="NEW: path to an already-generated pipeline result JSON file "
                             "(produced by run_pipeline.py --dataset --output ...). When "
                             "given, --n is ignored and NO pipeline calls are made — metrics "
                             "are computed directly from the stored trust_pct/true_label in "
                             "the file. Use this to evaluate ablation runs you've already "
                             "generated instead of re-running the live pipeline.")
    parser.add_argument("--n", type=int, default=200,
                        help="Number of TEST-split rows to evaluate (default: 200). "
                             "Ignored if --input is given.")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Score threshold for binary classification (default: 0.5)")
    parser.add_argument("--unverified-handling", choices=["abstain", "exclude"],
                        default=C.UNVERIFIED_HANDLING,
                        help="Ablation flag for live runs only. Ignored if --input is given.")
    parser.add_argument("--aggregation-mode", choices=["weighted_mean", "mean_min_coverage"],
                        default=C.AGGREGATION_MODE,
                        help="Ablation flag for live runs only. Ignored if --input is given.")
    parser.add_argument("--calibrated", action="store_true",
                        help="Apply calibration.py's fitted temperature to the pipeline's trust score")
    parser.add_argument("--literature-file", type=str, nargs="+", default=[],
                        help="Optional: path(s) to JSON file(s) of published papers' reported "
                             "metrics, for an extra comparison table. Omit entirely to just get "
                             "your own pipeline's metrics.")
    parser.add_argument("--no-genre-split", action="store_true",
                        help="Skip the genre-driven-subreddit-vs-everything-else diagnostic "
                             "breakdown (shown by default when a 'subreddit' column is available)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip generating diagnostic plots (ROC, PR curve, score "
                             "distribution, confusion matrix, coverage, genre comparison). "
                             "Plots are generated by default alongside the usual metrics.")
    parser.add_argument("--find-optimal-threshold", action="store_true",
                        help="Additionally report the Youden's-J-optimal decision threshold "
                             "and metrics at that threshold, alongside the usual threshold=0.5 "
                             "(or --threshold) results. Explicitly flags a degenerate result "
                             "(threshold that predicts nearly every row as one class) rather "
                             "than silently reporting a misleadingly high accuracy figure.")
    args = parser.parse_args()
    run(args.n, args.threshold, args.calibrated, args.literature_file,
        show_genre_split=not args.no_genre_split, make_plots=not args.no_plots,
        input_file=args.input,
        unverified_handling=args.unverified_handling,
        aggregation_mode=args.aggregation_mode,
        find_optimal=args.find_optimal_threshold)


if __name__ == "__main__":
    main()
