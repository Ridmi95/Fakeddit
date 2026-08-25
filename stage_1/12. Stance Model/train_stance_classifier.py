import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, classification_report,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    Trainer, TrainingArguments, EarlyStoppingCallback,
)

STAGE_1_ROOT = Path(__file__).parent.parent


def _find_stage_folder(root: Path, name_suffix: str) -> Path:
    matches = [p for p in root.iterdir() if p.is_dir() and p.name.endswith(name_suffix)]
    if not matches:
        return root / f"12. {name_suffix}"
    if len(matches) > 1:
        raise RuntimeError(f"Multiple stage folders match '{name_suffix}': {[p.name for p in matches]}.")
    return matches[0]


sys.path.insert(0, str(STAGE_1_ROOT / "config"))
import config as C

OUT_DIR = _find_stage_folder(STAGE_1_ROOT, "Stance Model")
DATA_DIR = OUT_DIR / "data"

MODEL_NAME = "xlm-roberta-base"
MAX_LENGTH = 256   
LABELS = ["unrelated", "discuss", "agree", "disagree"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

FNC1_BODIES_URL = "https://raw.githubusercontent.com/FakeNewsChallenge/fnc-1/master/train_bodies.csv"
FNC1_STANCES_URL = "https://raw.githubusercontent.com/FakeNewsChallenge/fnc-1/master/train_stances.csv"


def _download_fnc1_if_needed() -> tuple[Path, Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bodies_path = DATA_DIR / "train_bodies.csv"
    stances_path = DATA_DIR / "train_stances.csv"

    if not bodies_path.exists():
        print(f"Downloading {FNC1_BODIES_URL} ...")
        urllib.request.urlretrieve(FNC1_BODIES_URL, bodies_path)
    if not stances_path.exists():
        print(f"Downloading {FNC1_STANCES_URL} ...")
        urllib.request.urlretrieve(FNC1_STANCES_URL, stances_path)

    return bodies_path, stances_path


def _load_fnc1(n: int | None = None) -> pd.DataFrame:
    bodies_path, stances_path = _download_fnc1_if_needed()

    bodies = pd.read_csv(bodies_path)
    stances = pd.read_csv(stances_path)

    df = stances.merge(bodies, on="Body ID", how="inner")
    df = df.rename(columns={"Headline": "headline", "articleBody": "body", "Stance": "stance"})
    df = df[["headline", "body", "stance"]].dropna()
    df["label_id"] = df["stance"].map(LABEL2ID)

    if n is not None and len(df) > n:
        df, _ = train_test_split(df, train_size=n, stratify=df["label_id"], random_state=C.RANDOM_SEED)

    return df.reset_index(drop=True)


class StanceDataset(Dataset):
    def __init__(self, headlines: list[str], bodies: list[str], labels: list[int],
                 tokenizer, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(
            list(headlines), list(bodies), truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = F.cross_entropy(logits, labels, weight=self.class_weights.to(logits.device))
        return (loss, outputs) if return_outputs else loss


def _compute_class_weights(label_ids: pd.Series) -> torch.Tensor:
    counts = label_ids.value_counts().sort_index()
    n = len(label_ids)
    weights = n / (len(counts) * counts)
    weights = weights / weights.mean()
    return torch.tensor([weights.get(i, 1.0) for i in range(len(LABELS))], dtype=torch.float)


def _compute_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, preds, average="macro", zero_division=0),
    }


def run(epochs: int, batch_size: int, lr: float, n_train: int | None) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = OUT_DIR / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    print("Loading FNC-1 dataset ...")
    df = _load_fnc1(n=n_train)
    print(f"  Loaded {len(df)} (headline, body, stance) triples")
    print(f"  Label distribution:\n{df['stance'].value_counts()}")

    train_df, val_df = train_test_split(
        df, test_size=0.15, stratify=df["label_id"], random_state=C.RANDOM_SEED,
    )
    print(f"\n  Train: {len(train_df)}  Val: {len(val_df)}")

    print(f"\nLoading tokenizer + model ({MODEL_NAME}) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
    )

    train_ds = StanceDataset(train_df["headline"].tolist(), train_df["body"].tolist(),
                              train_df["label_id"].tolist(), tokenizer)
    val_ds = StanceDataset(val_df["headline"].tolist(), val_df["body"].tolist(),
                            val_df["label_id"].tolist(), tokenizer)

    class_weights = _compute_class_weights(train_df["label_id"])
    print(f"\nClass weights: {dict(zip(LABELS, class_weights.tolist()))}")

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

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\nTraining stance classifier ...")
    trainer.train()

    print("\nFinal validation evaluation ...")
    val_output = trainer.predict(val_ds)
    val_preds = np.argmax(val_output.predictions, axis=-1)
    report = classification_report(val_df["label_id"], val_preds, target_names=LABELS,
                                    output_dict=True, zero_division=0)
    final_model_dir = OUT_DIR / "final_model"
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))
    print(f"\nSaved final trained model to {final_model_dir}")

    result = {
        "model_name": MODEL_NAME,
        "labels": LABELS,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "class_weights": dict(zip(LABELS, class_weights.tolist())),
        "val_classification_report": report,
        "final_model_dir": str(final_model_dir),
    }

    out_path = OUT_DIR / "stance_classifier_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print("  VALIDATION RESULTS")
    print(f"  {'-'*40}")
    for label in LABELS:
        m = report[label]
        print(f"  {label:<12} precision={m['precision']:.3f}  recall={m['recall']:.3f}  "
              f"f1={m['f1-score']:.3f}  support={int(m['support'])}")
    print(f"  {'-'*40}")
    print(f"  macro avg    f1={report['macro avg']['f1-score']:.3f}")
    print(f"  accuracy     {report['accuracy']:.3f}")
    print(f"{'='*60}")
    print(f"Saved results to {out_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune XLM-RoBERTa on FNC-1 for real, trained stance detection "
                    "(agree/disagree/discuss/unrelated) — replaces the zero-shot NLI "
                    "approximation used earlier in trust_score.py."
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--n-train", type=int, default=None,
                        help="Cap total examples before train/val split (default: use "
                             "the full ~50k FNC-1 dataset). Useful for a quick smoke test.")
    args = parser.parse_args()
    run(args.epochs, args.batch_size, args.lr, args.n_train)


if __name__ == "__main__":
    main()
