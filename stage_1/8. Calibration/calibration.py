import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C


# ── loading pipeline batch output from disk ───────────────────────────────

def _load_pipeline_results(input_path: Path) -> tuple[np.ndarray, np.ndarray]:

    if not input_path.exists():
        raise FileNotFoundError(
            f"{input_path} not found.\n"
            f"Produce it first with:\n"
            f"  python run_pipeline.py --dataset --split val "
            f"--output {input_path.name}"
        )
    with open(input_path) as f:
        results = json.load(f)

    probs, labels = [], []
    n_skipped = 0
    for row in results:
        if row.get("trust_pct") is None:
            n_skipped += 1
            continue
        probs.append(row["trust_pct"] / 100.0)
        labels.append(row["true_label"])

    if n_skipped:
        print(f"Note: skipped {n_skipped}/{len(results)} rows with no trust_pct (no usable topics).")
    if not probs:
        raise ValueError(f"No usable rows found in {input_path} — every row had trust_pct = None.")

    return np.array(probs, dtype=np.float64), np.array(labels, dtype=np.int64)


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """logit(p) = ln(p / (1-p)), clipped away from 0/1 to avoid -inf/+inf."""
    eps = 1e-6
    p = np.clip(probs, eps, 1 - eps)
    return np.log(p / (1 - p))


# ── temperature fitting (binary / single-logit version) ──────────────────────

def fit_temperature(probs: np.ndarray, labels: np.ndarray, init_temp: float = C.TEMP_INIT) -> float:
    logits_t = torch.tensor(_probs_to_logits(probs), dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    log_temp  = torch.nn.Parameter(torch.log(torch.tensor(float(init_temp))))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.01, max_iter=50)
    bce       = nn.BCEWithLogitsLoss()

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp)
        loss = bce(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    return float(torch.exp(log_temp).item())


def _apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Re-derive calibrated probabilities: sigmoid(logit(p) / T)."""
    logits = _probs_to_logits(probs)
    return 1 / (1 + np.exp(-logits / temperature))


# ── calibration quality metric ────────────────────────────────────────────

def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = C.N_BINS) -> float:
    preds      = (probs >= 0.5).astype(int)
    correct    = (preds == labels).astype(float)
    confidence = np.where(preds == 1, probs, 1 - probs)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if not in_bin.any():
            continue
        bin_acc  = correct[in_bin].mean()
        bin_conf = confidence[in_bin].mean()
        ece += (in_bin.sum() / len(confidence)) * abs(bin_acc - bin_conf)
    return float(ece)


def _reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = C.N_BINS):
    """Return (bin_confidences, bin_accuracies, bin_counts) for plotting."""
    preds      = (probs >= 0.5).astype(int)
    correct    = (preds == labels).astype(float)
    confidence = np.where(preds == 1, probs, 1 - probs)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        counts.append(int(in_bin.sum()))
        if in_bin.any():
            confs.append(float(confidence[in_bin].mean()))
            accs.append(float(correct[in_bin].mean()))
        else:
            confs.append((lo + hi) / 2)
            accs.append(0.0)
    return confs, accs, counts


def _plot_reliability_diagram(probs_before, probs_after, labels, out_path: Path) -> None:
    """Save a before/after reliability diagram to out_path."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, probs, title in [
        (axes[0], probs_before, "Before calibration"),
        (axes[1], probs_after,  "After calibration"),
    ]:
        confs, accs, _ = _reliability_bins(probs, labels)
        ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
        ax.bar(confs, accs, width=1.0 / C.N_BINS, alpha=0.75, edgecolor="black", label="Pipeline")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Trust score (as confidence)")
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle("Reliability Diagram — Full Pipeline Trust Score (Validation Split)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ── entry point ────────────────────────────────────────────────────────────

def run(input_file: str = "pipeline_val_results_2000.json",
        output_file: str = "calibrated_temperature.json") -> dict:
    input_path = C.RESULTS_DIR / input_file
    probs_before, labels = _load_pipeline_results(input_path)

    ece_before  = expected_calibration_error(probs_before, labels)
    temperature = fit_temperature(probs_before, labels)
    probs_after = _apply_temperature(probs_before, temperature)
    ece_after   = expected_calibration_error(probs_after, labels)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "source_file": input_file,
        "temperature": round(temperature, 4),
        "ece_before":  round(ece_before, 4),
        "ece_after":   round(ece_after, 4),
        "n_rows":      int(len(labels)),
    }
    output_path = C.RESULTS_DIR / output_file
    with open(output_path, "w") as f:
        json.dump({**result, "source_file": str(input_path)}, f, indent=2)

    _plot_reliability_diagram(
        probs_before, probs_after, labels, C.RESULTS_DIR / "reliability_diagram.png"
    )

    print(f"\n{'='*60}")
    print(f"  Source: {input_file}  ({result['n_rows']} rows)")
    print(f"  Fitted temperature: {temperature:.4f}")
    print(f"  ECE before calibration: {ece_before:.4f}")
    print(f"  ECE after calibration:  {ece_after:.4f}")
    print(f"  Saved: {output_path}")
    print(f"  Saved: {C.RESULTS_DIR / 'reliability_diagram.png'}")
    print(f"{'='*60}")

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Fit temperature scaling for the pipeline's own trust score, from a saved batch run"
    )
    parser.add_argument("--input", type=str, default="pipeline_val_results.json",
                        help="Filename (inside config.RESULTS_DIR) of the val-split batch JSON "
                             "produced by run_pipeline.py --dataset --split val --output ...")
    parser.add_argument("--output", default="calibrated_temperature.json",
                        help="Calibration JSON filename saved in RESULTS_DIR")
    args = parser.parse_args()
    run(args.input, args.output)
