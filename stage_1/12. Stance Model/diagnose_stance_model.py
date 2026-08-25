import sys
from pathlib import Path

STAGE_1_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(STAGE_1_ROOT / "config"))
import config as C


def _find_stance_model_root() -> Path:
    for p in STAGE_1_ROOT.iterdir():
        if p.is_dir() and p.name.endswith("Stance Model"):
            return p
    return STAGE_1_ROOT / "12. Stance Model"


MODELS_TO_COMPARE = {
    "FNC-1 only (original)": "final_model",
    "FNC-1 + RumourEval (casual, continued)": "final_model_casual",
}

# WHY these specific examples: the first three are clean, formally-worded
# sentences (the original diagnostic set) — a baseline check that neither
# model regressed on the easy cases. The next several are deliberately
# SHORT and CASUAL/REDDIT-STYLE, since that's the exact text register
# RumourEval training was meant to help with — this is the set that
# actually tests whether the continuation helped.
EXAMPLES = [
    {
        "claim": "NASA discovered aliens on Mars",
        "article_text": "A viral post claimed NASA discovered aliens on Mars. "
                         "NASA officials have firmly denied this, calling the claim "
                         "completely false and unsupported by any evidence.",
        "expected": "disagree",
    },
    {
        "claim": "the vaccine is effective",
        "article_text": "Health officials confirmed today that the vaccine is highly "
                         "effective, with new data showing a 95% reduction in severe cases.",
        "expected": "agree",
    },
    {
        "claim": "the election results",
        "article_text": "Voters across the country went to the polls yesterday amid "
                         "record turnout for this year's election.",
        "expected": "unrelated or discuss",
    },
    {
        "claim": "the moon landing was fake",
        "article_text": "lol no it wasnt, this has been debunked so many times already",
        "expected": "disagree (casual, short denial)",
    },
    {
        "claim": "5G towers cause illness",
        "article_text": "yeah my uncle said the same thing, he swears by it tbh",
        "expected": "agree (casual, short agreement)",
    },
    {
        "claim": "the celebrity died",
        "article_text": "wait what?? source? that's crazy if true",
        "expected": "discuss/query (casual, uncertain reaction, neither confirms nor denies)",
    },
]


def _load_model(model_dir: Path):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    return tokenizer, model


def _predict(tokenizer, model, claim: str, article_text: str) -> dict:
    import torch
    inputs = tokenizer(claim, article_text[:1000], return_tensors="pt",
                       truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    id2label = model.config.id2label
    label_probs = {id2label[i]: round(probs[i].item(), 4) for i in range(len(probs))}
    return dict(sorted(label_probs.items(), key=lambda x: -x[1]))


def main():
    stance_root = _find_stance_model_root()

    loaded = {}
    for label, subfolder in MODELS_TO_COMPARE.items():
        model_dir = stance_root / subfolder
        if not model_dir.exists():
            print(f"SKIPPING '{label}' — {model_dir} does not exist yet.")
            continue
        print(f"Loading '{label}' from {model_dir} ...")
        loaded[label] = _load_model(model_dir)

    if not loaded:
        print("\nNo models found to compare. Run train_stance_classifier.py "
              "and/or finetune_stance_casual.py first.")
        return

    print()
    for ex in EXAMPLES:
        print("=" * 90)
        print(f"CLAIM: {ex['claim']!r}")
        print(f"TEXT: {ex['article_text'][:90]}")
        print(f"EXPECTED: {ex['expected']}")
        print("-" * 90)
        for label, (tokenizer, model) in loaded.items():
            sorted_probs = _predict(tokenizer, model, ex["claim"], ex["article_text"])
            top = list(sorted_probs.keys())[0]
            print(f"  [{label}]")
            print(f"    TOP PREDICTION: {top}")
            print(f"    FULL DISTRIBUTION: {sorted_probs}")
        print()


if __name__ == "__main__":
    main()
