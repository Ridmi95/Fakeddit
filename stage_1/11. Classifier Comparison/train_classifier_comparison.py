import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    Trainer, TrainingArguments, EarlyStoppingCallback,
)

STAGE_1_ROOT = Path(__file__).parent.parent


def _find_stage_folder(root: Path, name_suffix: str) -> Path:
    matches = [p for p in root.iterdir() if p.is_dir() and p.name.endswith(name_suffix)]
    if not matches:
        return root / f"11. {name_suffix}"
    if len(matches) > 1:
        raise RuntimeError(f"Multiple stage folders match '{name_suffix}': {[p.name for p in matches]}.")
    return matches[0]


sys.path.insert(0, str(STAGE_1_ROOT / "config"))
import config as C

OUT_DIR = _find_stage_folder(STAGE_1_ROOT, "Classifier Comparison")

MODEL_NAME = "xlm-roberta-base"
MAX_LENGTH = 128


# ─────────────────────────────────────────────────────────────────────────────
#  DATA
# ─────────────────────────────────────────────────────────────────────────────

def _load_splits(n_train: int | None, n_val: int | None, n_test: int | None) -> dict[str, pd.DataFrame]:
    df = pd.read_parquet(C.FAKEDDIT_CLEAN)
    if "split" not in df.columns:
        raise ValueError(f"No 'split' column found in {C.FAKEDDIT_CLEAN}. Re-run clean_fakeddit.py.")

    splits = {}
    caps = {"train": n_train, "val": n_val, "test": n_test}
    for split_name in ("train", "val", "test"):
        subset = df[df["split"] == split_name].copy()
        cap = caps[split_name]
        if cap is not None and len(subset) > cap:
            from sklearn.model_selection import train_test_split
            subset, _ = train_test_split(
                subset, train_size=cap, stratify=subset["label"], random_state=C.RANDOM_SEED,
            )
        splits[split_name] = subset.reset_index(drop=True)
        print(f"  {split_name:<5} rows: {len(subset):6d}  "
              f"real: {(subset['label']==1).mean()*100:.1f}%  fake: {(subset['label']==0).mean()*100:.1f}%")

    return splits


class FakedditDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(
            list(texts), truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ─────────────────────────────────────────────────────────────────────────────
#  LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()


class LossAwareTrainer(Trainer):
    def __init__(self, loss_type: str, class_weights: torch.Tensor | None,
                 focal_gamma: float, **kwargs):
        super().__init__(**kwargs)
        self.loss_type = loss_type
        self.class_weights = class_weights
        self.focal_gamma = focal_gamma

    def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        weights = self.class_weights.to(logits.device) if self.class_weights is not None else None

        if self.loss_type == "ce":
            loss = F.cross_entropy(logits, labels)
        elif self.loss_type == "weighted":
            loss = F.cross_entropy(logits, labels, weight=weights)
        elif self.loss_type == "focal":
            loss_fn = FocalLoss(alpha=weights, gamma=self.focal_gamma)
            loss = loss_fn(logits, labels)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type!r}")

        return (loss, outputs) if return_outputs else loss


def _compute_class_weights(labels: pd.Series) -> torch.Tensor:
    counts = labels.value_counts().sort_index()   # index 0, 1
    n = len(labels)
    weights = n / (len(counts) * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights.sort_index().values, dtype=torch.float)


# ─────────────────────────────────────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────────────────────────────────────

def _compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    preds = (probs >= 0.5).astype(int)

    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else None
    return {
        "accuracy":        accuracy_score(labels, preds),
        "f1_macro":        f1_score(labels, preds, average="macro", zero_division=0),
        "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
        "recall_macro":    recall_score(labels, preds, average="macro", zero_division=0),
        "roc_auc":         auc if auc is not None else float("nan"),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def run(loss_type: str, epochs: int, batch_size: int, lr: float, focal_gamma: float,
        n_train: int | None, n_val: int | None, n_test: int | None) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = OUT_DIR / "checkpoints" / loss_type
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading splits from {C.FAKEDDIT_CLEAN} ...")
    splits = _load_splits(n_train, n_val, n_test)

    print(f"\nLoading tokenizer + model ({MODEL_NAME}) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    train_ds = FakedditDataset(splits["train"]["text"].tolist(), splits["train"]["label"].tolist(), tokenizer)
    val_ds   = FakedditDataset(splits["val"]["text"].tolist(),   splits["val"]["label"].tolist(),   tokenizer)
    test_ds  = FakedditDataset(splits["test"]["text"].tolist(),  splits["test"]["label"].tolist(),  tokenizer)

    class_weights = None
    if loss_type in ("weighted", "focal"):
        class_weights = _compute_class_weights(splits["train"]["label"])
        print(f"Class weights (train-derived): fake={class_weights[0]:.4f}  real={class_weights[1]:.4f}")

    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=50,
        save_total_limit=2,
        seed=C.RANDOM_SEED,
        report_to=[],  
    )

    trainer = LossAwareTrainer(
        loss_type=loss_type,
        class_weights=class_weights,
        focal_gamma=focal_gamma,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"\nTraining with loss_type={loss_type} ...")
    trainer.train()

    print("\nEvaluating on held-out TEST split ...")
    test_output = trainer.predict(test_ds)
    test_metrics = _compute_metrics((test_output.predictions, test_output.label_ids))

    result = {
        "loss_type":  loss_type,
        "model_name": MODEL_NAME,
        "epochs":     epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "focal_gamma": focal_gamma if loss_type == "focal" else None,
        "n_train":    len(splits["train"]),
        "n_val":      len(splits["val"]),
        "n_test":     len(splits["test"]),
        "test_metrics": {k: (round(v, 4) if v == v else None) for k, v in test_metrics.items()},  # v==v filters NaN
    }

    out_path = OUT_DIR / f"classifier_results_{loss_type}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  TEST SPLIT RESULTS — loss_type={loss_type}")
    print(f"  {'-'*40}")
    for k, v in result["test_metrics"].items():
        print(f"  {k:<20}{v}")
    print(f"{'='*60}")
    print(f"Saved to {out_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune XLM-RoBERTa on Fakeddit's article-level label — an "
                    "upper-bound comparison point for the main explainable pipeline, "
                    "not a replacement for it."
    )
    parser.add_argument("--loss", type=str, required=True, choices=["ce", "weighted", "focal"],
                        help="ce = plain CrossEntropy, weighted = class-weighted CrossEntropy, "
                             "focal = Focal Loss (optionally also class-weighted)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--focal-gamma", type=float, default=2.0,
                        help="Focusing parameter for focal loss (default: 2.0, the "
                             "standard value from the original paper). Ignored for "
                             "other --loss values.")
    parser.add_argument("--n-train", type=int, default=None,
                        help="Cap training rows (default: use full train split). "
                             "Useful for a quick smoke test before a full run.")
    parser.add_argument("--n-val", type=int, default=None, help="Cap validation rows")
    parser.add_argument("--n-test", type=int, default=None, help="Cap test rows")
    args = parser.parse_args()

    run(args.loss, args.epochs, args.batch_size, args.lr, args.focal_gamma,
        args.n_train, args.n_val, args.n_test)


if __name__ == "__main__":
    main()
