from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless-safe backend — no display dependency
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
    confusion_matrix,
)

_FAKE_COLOR = "#264653"
_REAL_COLOR = "#E9A825"


def plot_roc_curve(scores: np.ndarray, y_true: np.ndarray, out_dir: Path) -> Path:
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color=_REAL_COLOR, linewidth=2, label=f"Pipeline (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Random (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Full Pipeline (Test Split)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    out_path = out_dir / "eval_01_roc_curve.png"
    fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def plot_pr_curve(scores: np.ndarray, y_true: np.ndarray, out_dir: Path) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recall, precision, color=_REAL_COLOR, linewidth=2, label=f"Pipeline (AP = {ap:.4f})")
    ax.axhline(baseline, color="grey", linestyle="--", linewidth=1,
               label=f"No-skill baseline (AP = {baseline:.4f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Full Pipeline (Test Split)", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    out_path = out_dir / "eval_02_precision_recall_curve.png"
    fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def plot_score_distribution(scores: np.ndarray, y_true: np.ndarray, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bins = np.linspace(0, 1, 26)
    ax.hist(scores[y_true == 0], bins=bins, alpha=0.65, label="Fake (label=0)",
            color=_FAKE_COLOR, edgecolor="black")
    ax.hist(scores[y_true == 1], bins=bins, alpha=0.65, label="Real (label=1)",
            color=_REAL_COLOR, edgecolor="black")
    ax.set_xlabel("Trust score (0-1)"); ax.set_ylabel("Number of articles")
    ax.set_title("Trust Score Distribution by Ground-Truth Label (Test Split)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / "eval_03_trust_score_distribution.png"
    fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def plot_confusion_matrix(scores: np.ndarray, y_true: np.ndarray, threshold: float, out_dir: Path) -> Path:
    preds = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Fake", "Pred: Real"])
    ax.set_yticklabels(["True: Fake", "True: Real"])
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontweight="bold", fontsize=14)
    ax.set_title(f"Confusion Matrix — Test Split (threshold={threshold})", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = out_dir / "eval_04_confusion_matrix.png"
    fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def plot_coverage(covered: np.ndarray, y_true: np.ndarray, out_dir: Path) -> Path:
    overall = covered.mean()
    fake_rate = covered[y_true == 0].mean() if (y_true == 0).any() else 0
    real_rate = covered[y_true == 1].mean() if (y_true == 1).any() else 0

    fig, ax = plt.subplots(figsize=(6, 5.5))
    bars = ax.bar(["Overall", "Fake articles", "Real articles"],
                   [overall*100, fake_rate*100, real_rate*100],
                   color=["grey", _FAKE_COLOR, _REAL_COLOR], edgecolor="black", width=0.55)
    for bar, val in zip(bars, [overall, fake_rate, real_rate]):
        ax.text(bar.get_x() + bar.get_width()/2, val*100 + 1, f"{val*100:.1f}%",
                ha="center", fontweight="bold")
    ax.set_ylabel("Coverage rate (%)"); ax.set_ylim(0, 105)
    ax.set_title("Stage 3 Evidence Coverage Rate — Test Split", fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "eval_05_coverage_breakdown.png"
    fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def plot_genre_comparison(genre_metrics: dict, other_metrics: dict, out_dir: Path) -> Path:
    metrics = ["accuracy", "f1_macro", "roc_auc"]
    genre_vals = [genre_metrics.get(m) or 0 for m in metrics]
    other_vals = [other_metrics.get(m) or 0 for m in metrics]

    x = range(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.bar([i - width/2 for i in x], genre_vals, width, label="Genre-driven subreddits",
           color=_FAKE_COLOR, edgecolor="black")
    ax.bar([i + width/2 for i in x], other_vals, width, label="Everything else",
           color=_REAL_COLOR, edgecolor="black")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(list(x)); ax.set_xticklabels(["Accuracy", "Macro F1", "ROC-AUC"])
    ax.set_ylabel("Score")
    ax.set_title("Genre-Driven vs. Non-Genre-Driven Subreddits\n"
                 "(structural label-vs-subreddit mismatch diagnostic)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / "eval_06_genre_split_comparison.png"
    fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def generate_all_plots(pipe_scores: np.ndarray, y_true: np.ndarray, pipe_covered: np.ndarray,
                        threshold: float, genre_metrics: dict | None, other_metrics: dict | None,
                        out_dir: Path) -> list[Path]:
    paths = []
    paths.append(plot_roc_curve(pipe_scores, y_true, out_dir))
    paths.append(plot_pr_curve(pipe_scores, y_true, out_dir))
    paths.append(plot_score_distribution(pipe_scores, y_true, out_dir))
    paths.append(plot_confusion_matrix(pipe_scores, y_true, threshold, out_dir))
    paths.append(plot_coverage(pipe_covered, y_true, out_dir))
    if genre_metrics is not None and other_metrics is not None:
        paths.append(plot_genre_comparison(genre_metrics, other_metrics, out_dir))
    return paths
