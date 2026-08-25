import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    roc_curve, roc_auc_score, precision_recall_curve, average_precision_score,
    confusion_matrix, accuracy_score, f1_score, precision_score, recall_score,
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
            f"Multiple stage folders match '{name_suffix}': {[p.name for p in matches]}."
        )
    return matches[0]


sys.path.insert(0, str(STAGE_1_ROOT / "config"))
import config as C

RESULTS_DIR = _find_stage_folder(STAGE_1_ROOT, "Evaluate") / "results"
_FAKE_COLOR = "#264653"
_REAL_COLOR = "#E9A825"


def _load_results(input_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (trust_pct_0_100, labels, covered_mask) for rows that have
    a non-None trust_pct — mirrors calibration.py's own loading logic."""
    with open(input_path) as f:
        results = json.load(f)

    trust, labels, covered = [], [], []
    for row in results:
        if row.get("trust_pct") is None:
            continue
        trust.append(row["trust_pct"])
        labels.append(row["true_label"])
        covered.append(row.get("coverage_rate", 0) > 0)

    if not trust:
        raise ValueError(f"No usable rows (all trust_pct were None) in {input_path}")

    return np.array(trust, dtype=float), np.array(labels, dtype=int), np.array(covered, dtype=bool)


# ─────────────────────────────────────────────────────────────────────────────
#  INDIVIDUAL PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curve(probs: np.ndarray, labels: np.ndarray, out_dir: Path) -> Path:
    fpr, tpr, _ = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color=_REAL_COLOR, linewidth=2, label=f"Pipeline (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Full Pipeline Trust Score", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()

    out_path = out_dir / "01_roc_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_precision_recall_curve(probs: np.ndarray, labels: np.ndarray, out_dir: Path) -> Path:
    precision, recall, _ = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)
    baseline = labels.mean()   # a no-skill classifier's precision = positive class rate

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recall, precision, color=_REAL_COLOR, linewidth=2, label=f"Pipeline (AP = {ap:.4f})")
    ax.axhline(baseline, color="grey", linestyle="--", linewidth=1,
               label=f"No-skill baseline (AP = {baseline:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Full Pipeline Trust Score", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()

    out_path = out_dir / "02_precision_recall_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_trust_score_distribution(probs: np.ndarray, labels: np.ndarray, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bins = np.linspace(0, 100, 26)
    ax.hist(probs[labels == 0], bins=bins, alpha=0.65, label="Fake (label=0)",
            color=_FAKE_COLOR, edgecolor="black")
    ax.hist(probs[labels == 1], bins=bins, alpha=0.65, label="Real (label=1)",
            color=_REAL_COLOR, edgecolor="black")
    ax.set_xlabel("Trust score (trust_pct)")
    ax.set_ylabel("Number of articles")
    ax.set_title("Trust Score Distribution by Ground-Truth Label", fontweight="bold")
    ax.legend()
    fig.tight_layout()

    out_path = out_dir / "03_trust_score_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_trust_score_boxplot(probs: np.ndarray, labels: np.ndarray, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    data = [probs[labels == 0], probs[labels == 1]]
    box_labels = ["Fake (label=0)", "Real (label=1)"]
    try:
        bp = ax.boxplot(data, tick_labels=box_labels, patch_artist=True,
                         medianprops={"color": "black", "linewidth": 2})
    except TypeError:
        bp = ax.boxplot(data, labels=box_labels, patch_artist=True,
                         medianprops={"color": "black", "linewidth": 2})
    for patch, color in zip(bp["boxes"], [_FAKE_COLOR, _REAL_COLOR]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    means = [d.mean() for d in data]
    for i, m in enumerate(means, 1):
        ax.scatter(i, m, marker="D", color="white", edgecolor="black", zorder=5, s=40)
        ax.text(i + 0.08, m, f"mean={m:.1f}", va="center", fontsize=9)

    ax.set_ylabel("Trust score (trust_pct)")
    ax.set_title("Trust Score Spread by Ground-Truth Label", fontweight="bold")
    fig.tight_layout()

    out_path = out_dir / "04_trust_score_boxplot.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_confusion_matrix(probs: np.ndarray, labels: np.ndarray, threshold: float, out_dir: Path) -> Path:
    preds = (probs >= threshold * 100).astype(int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Fake", "Pred: Real"])
    ax.set_yticklabels(["True: Fake", "True: Real"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontweight="bold", fontsize=14)
    ax.set_title(f"Confusion Matrix (threshold={threshold})", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    out_path = out_dir / "05_confusion_matrix.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_threshold_sweep(probs: np.ndarray, labels: np.ndarray, out_dir: Path) -> Path:
    thresholds = np.linspace(0.05, 0.95, 37)
    accs, f1s, precs, recs = [], [], [], []
    for t in thresholds:
        preds = (probs >= t * 100).astype(int)
        accs.append(accuracy_score(labels, preds))
        f1s.append(f1_score(labels, preds, average="macro", zero_division=0))
        precs.append(precision_score(labels, preds, average="macro", zero_division=0))
        recs.append(recall_score(labels, preds, average="macro", zero_division=0))

    best_f1_idx = int(np.argmax(f1s))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(thresholds, accs, label="Accuracy", linewidth=2)
    ax.plot(thresholds, f1s, label="Macro F1", linewidth=2)
    ax.plot(thresholds, precs, label="Macro Precision", linewidth=2, linestyle=":")
    ax.plot(thresholds, recs, label="Macro Recall", linewidth=2, linestyle=":")
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=1, label="Default threshold (0.5)")
    ax.axvline(thresholds[best_f1_idx], color="red", linestyle="--", linewidth=1,
               label=f"Best macro-F1 threshold ({thresholds[best_f1_idx]:.2f})")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Metric Sensitivity to Decision Threshold", fontweight="bold")
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = out_dir / "06_threshold_sweep.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_coverage_breakdown(covered: np.ndarray, labels: np.ndarray, out_dir: Path) -> Path:
    overall_rate = covered.mean()
    fake_rate = covered[labels == 0].mean() if (labels == 0).any() else 0
    real_rate = covered[labels == 1].mean() if (labels == 1).any() else 0

    fig, ax = plt.subplots(figsize=(6, 5.5))
    bars = ax.bar(
        ["Overall", "Fake articles", "Real articles"],
        [overall_rate * 100, fake_rate * 100, real_rate * 100],
        color=["grey", _FAKE_COLOR, _REAL_COLOR], edgecolor="black", width=0.55,
    )
    for bar, val in zip(bars, [overall_rate, fake_rate, real_rate]):
        ax.text(bar.get_x() + bar.get_width()/2, val*100 + 1, f"{val*100:.1f}%",
                ha="center", fontweight="bold")
    ax.set_ylabel("Coverage rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Stage 3 Evidence Coverage Rate", fontweight="bold")
    fig.tight_layout()

    out_path = out_dir / "07_coverage_breakdown.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_reliability_diagram(probs: np.ndarray, labels: np.ndarray, temperature: float,
                              out_dir: Path, n_bins: int = 10) -> Path:
    def _apply_temp(p, t):
        eps = 1e-6
        p = np.clip(p, eps, 1 - eps)
        logit = np.log(p / (1 - p))
        return 1 / (1 + np.exp(-logit / t))

    def _bins(p):
        preds = (p >= 0.5).astype(int)
        correct = (preds == labels).astype(float)
        confidence = np.where(preds == 1, p, 1 - p)
        edges = np.linspace(0, 1, n_bins + 1)
        confs, accs = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (confidence > lo) & (confidence <= hi)
            if mask.any():
                confs.append(confidence[mask].mean())
                accs.append(correct[mask].mean())
            else:
                confs.append((lo + hi) / 2)
                accs.append(0.0)
        return confs, accs

    probs_frac = probs / 100.0
    probs_after = _apply_temp(probs_frac, temperature)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, p, title in [(axes[0], probs_frac, "Before calibration"),
                         (axes[1], probs_after, "After calibration")]:
        confs, accs = _bins(p)
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
        ax.bar(confs, accs, width=1.0/n_bins, alpha=0.75, edgecolor="black", label="Pipeline")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Trust score (as confidence)")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle("Reliability Diagram — Full Pipeline Trust Score", fontweight="bold")
    fig.tight_layout()

    out_path = out_dir / "08_reliability_diagram.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run(input_file: str, threshold: float = 0.5, use_calibration: bool = False) -> list[Path]:
    input_path = RESULTS_DIR / input_file
    if not input_path.exists():
        raise FileNotFoundError(f"{input_path} not found.")

    probs, labels, covered = _load_results(input_path)
    print(f"Loaded {len(probs)} usable rows from {input_path}")
    print(f"Label balance: real={int((labels==1).sum())}  fake={int((labels==0).sum())}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    paths.append(plot_roc_curve(probs, labels, RESULTS_DIR))
    paths.append(plot_precision_recall_curve(probs, labels, RESULTS_DIR))
    paths.append(plot_trust_score_distribution(probs, labels, RESULTS_DIR))
    paths.append(plot_trust_score_boxplot(probs, labels, RESULTS_DIR))
    paths.append(plot_confusion_matrix(probs, labels, threshold, RESULTS_DIR))
    paths.append(plot_threshold_sweep(probs, labels, RESULTS_DIR))
    paths.append(plot_coverage_breakdown(covered, labels, RESULTS_DIR))

    if use_calibration:
        temp_path = RESULTS_DIR / "calibrated_temperature.json"
        if temp_path.exists():
            with open(temp_path) as f:
                temperature = json.load(f)["temperature"]
            paths.append(plot_reliability_diagram(probs, labels, temperature, RESULTS_DIR))
        else:
            print(f"WARNING: --calibrated requested but {temp_path} not found — "
                  f"skipping reliability diagram. Run calibration.py first.")

    print(f"\nSaved {len(paths)} plots to {RESULTS_DIR}:")
    for p in paths:
        print(f"  {p}")
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Generate diagnostic plots for the main 4-stage pipeline's "
                    "trust_pct output, from a saved batch results JSON."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Filename (inside config.RESULTS_DIR) of the batch JSON "
                             "produced by run_pipeline.py --dataset")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold for the confusion matrix plot (default: 0.5)")
    parser.add_argument("--calibrated", action="store_true",
                        help="Also generate the reliability diagram, using "
                             "calibration.py's saved temperature (must already exist)")
    args = parser.parse_args()
    run(args.input, threshold=args.threshold, use_calibration=args.calibrated)


if __name__ == "__main__":
    main()
