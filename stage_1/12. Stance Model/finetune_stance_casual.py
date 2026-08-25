import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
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
    for p in root.iterdir():
        if p.is_dir() and p.name.endswith(name_suffix):
            return p
    return root / f"12. {name_suffix}"


sys.path.insert(0, str(STAGE_1_ROOT / "config"))
import config as C

OUT_DIR = _find_stage_folder(STAGE_1_ROOT, "Stance Model")
BASE_MODEL_DIR = OUT_DIR / "final_model"          
OUT_MODEL_DIR = OUT_DIR / "final_model_casual"    
MAX_LENGTH = 256
LABELS = ["unrelated", "discuss", "agree", "disagree"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
RUMOUREVAL_LABEL_MAP = {
    0: "agree",      # support
    1: "disagree",   # deny
    2: "discuss",    # query
    3: None,         # comment — DROPPED, see WHY note above
}


def _download_rumoureval_if_needed() -> Path:
    import urllib.request
    import json as _json

    DATA_DIR = OUT_DIR / "data"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = DATA_DIR / "rumoureval_2019_train.parquet"

    if parquet_path.exists():
        return parquet_path

    api_url = "https://huggingface.co/api/datasets/strombergnlp/rumoureval_2019/parquet"
    print(f"Looking up Parquet file URL via {api_url} ...")
    with urllib.request.urlopen(api_url) as resp:
        listing = _json.loads(resp.read())
    train_url = None
    if isinstance(listing, list):
        for entry in listing:
            if "train" in entry.get("split", "") or "train" in entry.get("url", ""):
                train_url = entry["url"]
                break
    elif isinstance(listing, dict):
        # nested {config_name: {split_name: [urls...]}} shape
        for config_splits in listing.values():
            if isinstance(config_splits, dict) and "train" in config_splits:
                candidate = config_splits["train"]
                train_url = candidate[0] if isinstance(candidate, list) else candidate
                break

    if train_url is None:
        raise RuntimeError(
            f"Could not find a 'train' split URL in the Parquet API response: {listing}. "
            f"Check https://huggingface.co/datasets/strombergnlp/rumoureval_2019/tree/"
            f"refs%2Fconvert%2Fparquet manually and hardcode the correct URL if needed."
        )

    print(f"Downloading {train_url} ...")
    urllib.request.urlretrieve(train_url, parquet_path)

    return parquet_path


def _load_rumoureval(n: int | None = None) -> "pd.DataFrame":
    import pandas as pd

    print("Loading RumourEval 2019 (casual Twitter + Reddit replies) ...")
    parquet_path = _download_rumoureval_if_needed()
    train_split = pd.read_parquet(parquet_path).to_dict(orient="records")

    rows = []
    for row in train_split:
        mapped_label = RUMOUREVAL_LABEL_MAP.get(row["label"])
        if mapped_label is None or not row.get("source_text") or not row.get("reply_text"):
            continue
        rows.append({
            "claim": row["source_text"],
            "text": row["reply_text"],
            "label_id": LABEL2ID[mapped_label],
        })

    df = pd.DataFrame(rows)
    print(f"  Loaded {len(df)} usable (claim, reply, label) rows")
    print(f"  Label distribution (mapped):\n{df['label_id'].map(ID2LABEL).value_counts()}")

    if n is not None and len(df) > n:
        df, _ = train_test_split(df, train_size=n, stratify=df["label_id"], random_state=C.RANDOM_SEED)

    return df.reset_index(drop=True)


class StanceDataset(Dataset):
    def __init__(self, claims: list[str], texts: list[str], labels: list[int],
                 tokenizer, max_length: int = MAX_LENGTH):
        self.encodings = tokenizer(
            list(claims), list(texts), truncation=True, padding="max_length",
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


def _compute_class_weights(label_ids) -> torch.Tensor:
    import pandas as pd
    counts = pd.Series(label_ids).value_counts().sort_index()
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
    if not BASE_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"{BASE_MODEL_DIR} not found. Run train_stance_classifier.py first — "
            f"this script CONTINUES fine-tuning that model, it doesn't start fresh."
        )

    checkpoints_dir = OUT_DIR / "checkpoints_casual"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    df = _load_rumoureval(n=n_train)
    train_df, val_df = train_test_split(
        df, test_size=0.15, stratify=df["label_id"], random_state=C.RANDOM_SEED,
    )
    print(f"\n  Train: {len(train_df)}  Val: {len(val_df)}")

    print(f"\nLoading BASE model (already trained on FNC-1) from {BASE_MODEL_DIR} ...")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(BASE_MODEL_DIR))

    train_ds = StanceDataset(train_df["claim"].tolist(), train_df["text"].tolist(),
                              train_df["label_id"].tolist(), tokenizer)
    val_ds = StanceDataset(val_df["claim"].tolist(), val_df["text"].tolist(),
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
        save_only_model=True,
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

    print("\nContinuing fine-tuning on RumourEval 2019 (casual text) ...")
    trainer.train()

    print("\nFinal validation evaluation ...")
    val_output = trainer.predict(val_ds)
    val_preds = np.argmax(val_output.predictions, axis=-1)
    report = classification_report(val_df["label_id"], val_preds,
                                    labels=list(range(len(LABELS))), target_names=LABELS,
                                    output_dict=True, zero_division=0)

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUT_MODEL_DIR))
    tokenizer.save_pretrained(str(OUT_MODEL_DIR))
    print(f"\nSaved continued-fine-tuned model to {OUT_MODEL_DIR}")
    print("NOTE: the original FNC-1-only model at", BASE_MODEL_DIR, "is UNCHANGED.")
    print("To actually USE this new model, update trust_score.py's model directory "
          "to point at 'final_model_casual' instead of 'final_model' once you've "
          "confirmed it performs better on real examples.")

    result = {
        "base_model_dir": str(BASE_MODEL_DIR),
        "output_model_dir": str(OUT_MODEL_DIR),
        "dataset": "RumourEval 2019 (strombergnlp/rumoureval_2019)",
        "n_train": len(train_df),
        "n_val": len(val_df),
        "epochs": epochs,
        "learning_rate": lr,
        "class_weights": dict(zip(LABELS, class_weights.tolist())),
        "val_classification_report": report,
    }
    out_path = OUT_DIR / "stance_classifier_casual_results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print("  VALIDATION RESULTS (after continued fine-tuning on casual text)")
    for label in LABELS:
        m = report[label]
        print(f"  {label:<12} precision={m['precision']:.3f}  recall={m['recall']:.3f}  "
              f"f1={m['f1-score']:.3f}  support={int(m['support'])}")
    print(f"  macro avg f1={report['macro avg']['f1-score']:.3f}   accuracy={report['accuracy']:.3f}")
    print(f"{'='*60}")
    print(f"Saved results to {out_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Continue fine-tuning the FNC-1 stance classifier on RumourEval 2019's "
                    "casual Twitter/Reddit replies, to close the domain-shift gap found "
                    "during real-example diagnostic testing."
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5,
                        help="Lower than the original 2e-5 training run — see module "
                             "docstring's WHY note on continued fine-tuning.")
    parser.add_argument("--n-train", type=int, default=None,
                        help="Cap total examples before train/val split (default: use "
                             "the full RumourEval 2019 train split). Useful for a smoke test.")
    args = parser.parse_args()
    run(args.epochs, args.batch_size, args.lr, args.n_train)


if __name__ == "__main__":
    main()
