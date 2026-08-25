"""
evaluate_subjectivity.py
python evaluate_subjectivity.py --method score --n 1000 --plot
cd "10. Multilingual Eval"     (or wherever you place this — anywhere under stage_1/ works)
python evaluate_subjectivity.py
python evaluate_subjectivity.py --languages english arabic
python evaluate_subjectivity.py --n 300
─────────────
STAGE — Evaluates Stage 1 (topic extraction) + the phrase-quality filter
(AgentVerifier._is_checkable_phrase, Stage 3) against CheckThat! 2025
Task 1's human-annotated Subjectivity Detection dataset, across 9
languages.

WHY only Stage 1 + the checkability filter, not the full 4-stage
pipeline: this dataset's ground truth is SUBJ/OBJ (subjective opinion vs.
objective factual statement) at the SENTENCE level — it has no real/fake
label, so trust_pct (the full pipeline's output) has nothing to be
compared against here. Stage 2 (position ranking) assumes an article with
title/body zones, which a single isolated sentence doesn't have. Stage
3/4's fact-check APIs verify specific claims' truth value, not whether a
sentence is opinion vs. fact. Only Stage 1 + the checkability filter
operate on exactly what this dataset provides (raw sentence text) and
produce something directly comparable to SUBJ/OBJ: "did this sentence
produce any checkable topic phrase at all."

WHY the mapping is "topic extracted AND passes _is_checkable_phrase" ->
predicted OBJ, else -> predicted SUBJ: an objective, factual sentence
should contain an extractable, checkable claim; a subjective/opinion
sentence should not (or should get filtered out as too vague/generic).
This is exactly the implicit assumption Stage 1 + the checkability filter
already make about English Fakeddit text — this script tests whether that
assumption holds across languages, using real human-annotated ground
truth for the first time in this project.

WHY "Zero-shot" is tracked as a column but its meaning is weaker here
than for a typical CheckThat! competition submission: this project's
Stage 1 (KeyBERT + a pretrained multilingual embedding model) is never
fine-tuned on ANY of this dataset's train/dev splits — unlike competition
systems that explicitly train per-language classifiers. So every language
is, in a sense, already zero-shot for this pipeline. The column is kept
because it still tells you which languages had prior data available IN
PRINCIple (useful context for readers), even though this project's own
approach doesn't use it.

Dataset layout expected (adjust LANGUAGES below if yours differs):
    <CHECKTHAT_DIR>/<folder>/<labeled_filename>
        e.g. .../arabic/test_ar_labeled.tsv
Each file must have (at minimum) "sentence" and "label" columns
(label values: "SUBJ" or "OBJ"), in any column order — this script
selects by column NAME, not position, since column order differs between
languages in the raw CheckThat! release (confirmed: Arabic has
sentence_id, sentence, label; English has sentence, label, sentence_id).

Usage:
    python evaluate_subjectivity.py
    python evaluate_subjectivity.py --languages english arabic greek
    python evaluate_subjectivity.py --n 300
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # WHY: headless-safe backend, works identically whether
                        # run from a terminal, a script, or a notebook cell —
                        # no dependency on a display being available.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, f1_score

STAGE_1_ROOT = Path(__file__).parent.parent


def _find_stage_folder(root: Path, name_suffix: str) -> Path:
    """Same filesystem-verified folder lookup used by evaluate.py and
    run_pipeline.py — see either file's module docstring for why a
    hardcoded numeric prefix is avoided (this project's stage folders
    have been renumbered more than once during development)."""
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
sys.path.insert(0, str(_find_stage_folder(STAGE_1_ROOT, "Topic Extraction")))
sys.path.insert(0, str(_find_stage_folder(STAGE_1_ROOT, "Agent Verifier")))

import config as C
from topic_extraction import TopicExtractor
from agent_verifier import AgentVerifier

# WHY this lives here rather than in config.py: this dataset is specific
# to this one evaluation script, unlike FAKEDDIT_TSV which many stage
# scripts share — no need to add project-wide config surface for a
# single-script dependency. Adjust this path if your actual folder name
# on Drive/local differs from what was confirmed via `find` during
# development.
CHECKTHAT_DIR = C.PROJECT_ROOT / "reference" / "all_samples"/"clef2025-checkthat-lab-main"/"task1"/"data"

# ─────────────────────────────────────────────────────────────────────────────
#  LANGUAGE REGISTRY
# ─────────────────────────────────────────────────────────────────────────────
# WHY Bulgarian uses "dev_test_bg.tsv" instead of a "test_bg_labeled.tsv"
# like every other language: the raw CheckThat! release does not include
# a separate labeled test file for Bulgarian (confirmed via `find` on the
# actual downloaded folder) — dev_test_bg.tsv is the labeled evaluation
# file actually available for this language. Every other language uses
# its proper held-out labeled test split.
LANGUAGES: dict[str, dict] = {
    "arabic":     {"folder": "arabic",     "file": "test_ar_labeled.tsv",           "dev_file": "dev_ar.tsv",  "zero_shot": False},
    "bulgarian":  {"folder": "bulgarian",  "file": "dev_test_bg.tsv",               "dev_file": "dev_bg.tsv",  "zero_shot": False},
    "german":     {"folder": "german",     "file": "test_de_labeled.tsv",           "dev_file": "dev_de.tsv",  "zero_shot": False},
    "italian":    {"folder": "italian",    "file": "test_it_labeled.tsv",           "dev_file": "dev_it.tsv",  "zero_shot": False},
    "english":    {"folder": "english",    "file": "test_en_labeled.tsv",           "dev_file": "dev_en.tsv",  "zero_shot": False},
    "greek":      {"folder": "greek",      "file": "test_gr_labeled.tsv",           "dev_file": None,          "zero_shot": True},
    "polish":     {"folder": "polish",     "file": "test_pol_labeled.tsv",          "dev_file": None,          "zero_shot": True},
    "romanian":   {"folder": "romanian",   "file": "test_ro_labeled.tsv",           "dev_file": None,          "zero_shot": True},
    "ukrainian":  {"folder": "ukrainian",  "file": "test_ukr_labeled.tsv",          "dev_file": None,          "zero_shot": True},
}

_extractor = TopicExtractor()


def _load_language_data(language: str, n: int | None = None, use_dev: bool = False) -> pd.DataFrame:
    spec = LANGUAGES[language]
    filename = spec["dev_file"] if use_dev else spec["file"]
    if filename is None:
        raise ValueError(f"No dev file available for '{language}' (zero-shot language).")
    path = CHECKTHAT_DIR / spec["folder"] / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Check CHECKTHAT_DIR at the top of this "
            f"file matches where you actually downloaded the CheckThat! "
            f"task1/data folder, and that the filename for '{language}' "
            f"matches what's actually on disk."
        )

    # WHY quoting=csv.QUOTE_NONE: the raw Arabic/etc. TSVs contain
    # embedded literal double-quote characters inside sentence text
    # (confirmed via `head` during development — e.g. doubled "" marks)
    # that are NOT meant to be interpreted as CSV quoting. Standard
    # quote-aware parsing can misparse rows because of this; disabling
    # quote interpretation entirely (treating " as a normal character) is
    # the robust choice for this specific dataset's formatting.
    df = pd.read_csv(
        path, sep="\t", quoting=csv.QUOTE_NONE, engine="python",
        on_bad_lines="warn",
    )

    missing = {"sentence", "label"} - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing expected column(s) {missing}. "
            f"Actual columns: {df.columns.tolist()}"
        )

    df = df[["sentence", "label"]].dropna(subset=["sentence", "label"]).copy()
    df["label"] = df["label"].str.strip().str.upper()
    df = df[df["label"].isin(["SUBJ", "OBJ"])]   # drop any stray/malformed rows

    if n is not None and len(df) > n:
        # WHY plain .sample() here, not clean_fakeddit.py's stratified
        # train_test_split pattern: this is evaluation-only sampling for
        # a quick run-time budget, not a train/val/test split that needs
        # to stay reproducible/non-overlapping across scripts — a simple
        # random sample with a fixed seed is sufficient and simpler.
        df = df.sample(n=n, random_state=C.RANDOM_SEED)

    return df.reset_index(drop=True)


def _extract_phrases(text: str) -> list[str]:
    """
    Run Stage 1's topic extractor on a single sentence and return a flat
    list of phrase strings.

    WHY tuple unpacking, not a defensive isinstance check: confirmed
    directly from topic_extraction.py's own signature —
    `def extract(self, text, top_k=...) -> list[tuple[str, float]]` —
    extract() always returns a list of (phrase, score) tuples, never
    objects or dicts. An earlier version of this function guessed at
    several possible shapes (str / dict / object-with-.phrase) and
    silently produced an EMPTY string for every single candidate here,
    since a tuple matches none of those cases and getattr(tuple,
    "phrase", "") always falls through to the default. That bug made
    every sentence in every language look identical (0% OBJ recall, 100%
    SUBJ recall) — not a real multilingual finding, just this function
    never actually extracting anything. Matching the real, confirmed
    return type directly removes the guesswork entirely.
    """
    candidates = _extractor.extract(text)
    return [phrase for phrase, _score in candidates if phrase]


def _predict_label(text: str) -> str:
    """
    OBJ if at least one extracted phrase passes the checkability filter,
    SUBJ otherwise (no topics extracted at all, or every extracted
    phrase was filtered out as too generic/short to be a real claim).

    WHY very short sentences (under 20 characters) always predict SUBJ:
    topic_extraction.py's extract() itself returns [] for any text under
    20 characters (`if not text or len(text.strip()) < 20: return []`),
    by that file's own design — not something this script controls or
    should route around. This is a real, worth-documenting constraint on
    this evaluation's results (very short OBJ sentences will always be
    mispredicted as SUBJ), not a bug in this script.

    WHY this method alone is a blunt instrument (confirmed empirically,
    not just suspected): _is_checkable_phrase only rejects single
    generic words — it has no linguistic mechanism for distinguishing
    "the moon is made of cheese" (checkable, false) from "the moon looks
    lovely tonight" (opinion) — both produce a passing multi-word phrase.
    A first full run on n=1000 Arabic sentences confirmed this: 100% OBJ
    recall, 0% SUBJ recall — every sentence predicted OBJ. See
    _predict_label_by_score below for an alternative signal that doesn't
    have this specific blind spot.
    """
    phrases = _extract_phrases(text)
    if any(AgentVerifier._is_checkable_phrase(p) for p in phrases):
        return "OBJ"
    return "SUBJ"


def _max_relevance_score(text: str) -> float:
    """
    Return the highest KeyBERT relevance/cosine-similarity score among
    this sentence's extracted candidates, or 0.0 if none were extracted.

    WHY this signal, not a new model: extract() already computes a
    relevance score for every candidate phrase (cosine similarity between
    the phrase's embedding and the full sentence's embedding) as part of
    its normal operation — this reuses that existing, free computation
    rather than adding a new model or API dependency. The hypothesis
    being tested: an objective/factual sentence tends to have a clear,
    concrete "aboutness" that produces one dominant, high-relevance
    keyphrase, while a vague or opinion-laden sentence tends to produce
    more diffuse, lower-relevance candidates. This is an empirical
    hypothesis to TEST, not an assumed fact — see tune_threshold() below,
    which checks it directly against real labeled dev data before this
    signal is trusted for anything.
    """
    candidates = _extractor.extract(text)
    if not candidates:
        return 0.0
    return max(score for _phrase, score in candidates)


def _predict_label_by_score(text: str, threshold: float) -> str:
    """OBJ if the top extracted phrase's relevance score meets or exceeds
    threshold, SUBJ otherwise. threshold should come from tune_threshold()
    on real labeled dev data, not be guessed."""
    return "OBJ" if _max_relevance_score(text) >= threshold else "SUBJ"


def tune_threshold(dev_language: str = "english", n: int | None = None) -> dict:
    """
    Fit a relevance-score threshold on one language's LABELED DEV split
    (never the test split — tuning on test data would invalidate any
    test-set result computed with the resulting threshold), by grid
    search over macro-F1.

    WHY English by default, applied to every OTHER language too: the
    embedding model (paraphrase-multilingual-mpnet-base-v2) shares one
    embedding space across languages — the same relevance-score
    threshold is being tested for whether it transfers cross-lingually,
    which is itself part of what this evaluation is trying to find out.
    This is exactly the kind of thing to verify empirically per-language
    in the final results table, not assume in advance.
    """
    df = _load_language_data(dev_language, n=n, use_dev=True)
    print(f"Tuning threshold on {dev_language} dev set ({len(df)} rows)...")

    scores = []
    for i, text in enumerate(df["sentence"], 1):
        scores.append(_max_relevance_score(text))
        if i % 50 == 0:
            print(f"  ...{i}/{len(df)} scored")

    y_true = df["label"].tolist()
    best_threshold, best_f1 = 0.0, -1.0
    for t in [round(x * 0.02, 2) for x in range(0, 51)]:   # 0.00 to 1.00 step 0.02
        y_pred = ["OBJ" if s >= t else "SUBJ" for s in scores]
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        if f1 > best_f1:
            best_threshold, best_f1 = t, f1

    print(f"Best threshold: {best_threshold}  (macro F1 on {dev_language} dev = {best_f1:.4f})")
    return {"threshold": best_threshold, "dev_macro_f1": best_f1, "dev_language": dev_language, "n_dev_rows": len(df)}


def run(languages: list[str], n: int | None, method: str = "filter",
        score_threshold: float | None = None) -> dict:
    all_results: dict[str, dict] = {}

    for language in languages:
        print(f"\n{'='*70}")
        print(f"  {language.upper()}  (zero_shot={LANGUAGES[language]['zero_shot']}, method={method})")
        print(f"{'='*70}")

        df = _load_language_data(language, n=n)
        print(f"  Loaded {len(df)} labeled sentences")
        print(f"  Label balance: {df['label'].value_counts().to_dict()}")

        y_true = df["label"].tolist()
        y_pred = []
        for i, text in enumerate(df["sentence"], 1):
            if method == "score":
                y_pred.append(_predict_label_by_score(text, score_threshold))
            else:
                y_pred.append(_predict_label(text))
            if i % 50 == 0:
                print(f"    ...{i}/{len(df)} done")

        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        obj_recall = report.get("OBJ", {}).get("recall")
        subj_recall = report.get("SUBJ", {}).get("recall")

        print(f"\n  % OBJ correctly given a topic:   "
              f"{obj_recall*100:.1f}%" if obj_recall is not None else "  n/a")
        print(f"  % SUBJ correctly filtered out:   "
              f"{subj_recall*100:.1f}%" if subj_recall is not None else "  n/a")
        print(f"  Macro F1:                        {macro_f1:.4f}")

        all_results[language] = {
            "zero_shot":            LANGUAGES[language]["zero_shot"],
            "n_rows":               len(df),
            "label_balance":        df["label"].value_counts().to_dict(),
            "obj_recall_pct":       round(obj_recall * 100, 2) if obj_recall is not None else None,
            "subj_recall_pct":      round(subj_recall * 100, 2) if subj_recall is not None else None,
            "macro_f1":             round(macro_f1, 4),
            "full_classification_report": report,
        }

    # ── Summary table ──────────────────────────────────────────────────
    print(f"\n\n{'='*90}")
    print("  SUMMARY — Stage 1 + checkability filter vs. CheckThat! 2025 Task 1 (Subjectivity)")
    print(f"{'='*90}")
    header = f"  {'Language':<14}{'Zero-shot':<12}{'% OBJ->topic':<15}{'% SUBJ->filtered':<18}{'Macro F1':<10}"
    print(header)
    print(f"  {'-'*86}")
    for language, res in all_results.items():
        zs = "Yes" if res["zero_shot"] else "No"
        obj = f"{res['obj_recall_pct']:.1f}%" if res["obj_recall_pct"] is not None else "n/a"
        subj = f"{res['subj_recall_pct']:.1f}%" if res["subj_recall_pct"] is not None else "n/a"
        print(f"  {language:<14}{zs:<12}{obj:<15}{subj:<18}{res['macro_f1']:<10.4f}")
    print(f"{'='*90}")

    out_dir = _find_stage_folder(STAGE_1_ROOT, "Multilingual Eval") if any(
        p.name.endswith("Multilingual Eval") for p in STAGE_1_ROOT.iterdir() if p.is_dir()
    ) else STAGE_1_ROOT / "10. Multilingual Eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"subjectivity_eval_results_{method}.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full results to {out_path}")

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
#  PLOTTING — dissertation-ready comparison figures
# ─────────────────────────────────────────────────────────────────────────────
# WHY these three specific plots, not more: each answers one distinct
# question this evaluation was designed to test — (1) does the score
# method actually beat the filter method, (2) does the score method
# genuinely discriminate both classes or just favour one, (3) does the
# improvement survive on languages with no training/dev data at all. A
# fourth plot per language, or per-language confusion matrices, would add
# volume without adding a new conclusion — these three are the ones
# worth putting in a dissertation body, with the full JSON as an appendix
# for anyone wanting per-language detail beyond these summaries.

_PALETTE = {
    "filter": "#264653",   # navy — matches this project's EDA palette (fake/baseline)
    "score":  "#E9A825",   # amber — matches this project's EDA palette (real/improved)
}


def _load_results(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the evaluation first with the matching "
            f"--method, or point --filter-json/--score-json at the correct file."
        )
    with open(path) as f:
        data = json.load(f)
    data.pop("_threshold_tuning", None)   # metadata, not a per-language result
    return data


def plot_macro_f1_comparison(filter_results: dict, score_results: dict, out_dir: Path) -> Path:
    """Grouped bar chart: macro F1 per language, filter method vs score
    method side by side. This is the single most important plot — it's
    the direct answer to "did the new signal actually help."
    """
    languages = [l for l in filter_results if l in score_results]
    filter_f1 = [filter_results[l]["macro_f1"] for l in languages]
    score_f1  = [score_results[l]["macro_f1"] for l in languages]

    x = range(len(languages))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar([i - width/2 for i in x], filter_f1, width, label="Filter method",
           color=_PALETTE["filter"], edgecolor="black")
    ax.bar([i + width/2 for i in x], score_f1, width, label="Score method",
           color=_PALETTE["score"], edgecolor="black")

    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="Macro F1 = 0.5")
    ax.set_xticks(list(x))
    ax.set_xticklabels([l.capitalize() for l in languages], rotation=30, ha="right")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, max(max(filter_f1), max(score_f1)) * 1.2)
    ax.set_title("Stage 1 Subjectivity Discrimination — Filter vs. Score Method\n"
                 "(CheckThat! 2025 Task 1, per language)", fontweight="bold")
    ax.legend()
    fig.tight_layout()

    out_path = out_dir / "01_macro_f1_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_recall_balance(results: dict, out_dir: Path, method_label: str, filename: str) -> Path:
    """Grouped bar chart: OBJ recall vs SUBJ recall per language, for ONE
    method. Run this once for each method to show, visually, whether a
    method is genuinely discriminating both classes (bars of similar
    height) or just defaulting to one class (one bar near 0, the other
    near 100) — this is what makes the filter method's real weakness, and
    the score method's real improvement, visible at a glance rather than
    buried in a table.
    """
    languages = list(results.keys())
    obj_recall = [results[l]["obj_recall_pct"] for l in languages]
    subj_recall = [results[l]["subj_recall_pct"] for l in languages]

    x = range(len(languages))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar([i - width/2 for i in x], obj_recall, width, label="% OBJ correctly given a topic",
           color=_PALETTE["filter"], edgecolor="black")
    ax.bar([i + width/2 for i in x], subj_recall, width, label="% SUBJ correctly filtered out",
           color=_PALETTE["score"], edgecolor="black")

    ax.set_xticks(list(x))
    ax.set_xticklabels([l.capitalize() for l in languages], rotation=30, ha="right")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Per-Class Recall Balance — {method_label}\n"
                 f"(even bars = genuine discrimination; lopsided bars = single-class bias)",
                 fontweight="bold")
    ax.legend()
    fig.tight_layout()

    out_path = out_dir / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_zero_shot_comparison(score_results: dict, out_dir: Path) -> Path:
    """Bar chart: average macro F1 for zero-shot vs. non-zero-shot
    languages, using the score method. This is the generalization claim —
    does the signal (tuned only on English dev data) transfer to languages
    with no training/dev data at all.
    """
    zero_shot_f1 = [r["macro_f1"] for r in score_results.values() if r["zero_shot"]]
    non_zero_shot_f1 = [r["macro_f1"] for r in score_results.values() if not r["zero_shot"]]

    avg_zero_shot = sum(zero_shot_f1) / len(zero_shot_f1) if zero_shot_f1 else 0
    avg_non_zero_shot = sum(non_zero_shot_f1) / len(non_zero_shot_f1) if non_zero_shot_f1 else 0

    fig, ax = plt.subplots(figsize=(6, 5.5))
    bars = ax.bar(
        ["Non-zero-shot\n(train/dev available)", "Zero-shot\n(no train/dev)"],
        [avg_non_zero_shot, avg_zero_shot],
        color=[_PALETTE["filter"], _PALETTE["score"]], edgecolor="black", width=0.5,
    )
    for bar, val in zip(bars, [avg_non_zero_shot, avg_zero_shot]):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01, f"{val:.4f}",
                ha="center", fontweight="bold")

    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.set_ylabel("Average Macro F1")
    ax.set_ylim(0, max(avg_zero_shot, avg_non_zero_shot) * 1.3)
    ax.set_title("Cross-Lingual Generalization — Score Method\n"
                 "(threshold tuned only on English dev data)", fontweight="bold")
    fig.tight_layout()

    out_path = out_dir / "03_zero_shot_generalization.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def make_all_plots(filter_json: Path, score_json: Path, out_dir: Path) -> list[Path]:
    filter_results = _load_results(filter_json)
    score_results  = _load_results(score_json)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    paths.append(plot_macro_f1_comparison(filter_results, score_results, out_dir))
    paths.append(plot_recall_balance(filter_results, out_dir, "Filter Method",
                                      "02a_recall_balance_filter.png"))
    paths.append(plot_recall_balance(score_results, out_dir, "Score Method",
                                      "02b_recall_balance_score.png"))
    paths.append(plot_zero_shot_comparison(score_results, out_dir))

    print(f"\nSaved {len(paths)} plots to {out_dir}:")
    for p in paths:
        print(f"  {p}")
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 1 topic extraction against CheckThat! 2025 "
                    "Task 1 Subjectivity Detection gold labels, across languages."
    )
    parser.add_argument("--languages", type=str, nargs="+", default=list(LANGUAGES.keys()),
                        choices=list(LANGUAGES.keys()),
                        help="Which languages to evaluate (default: all 9)")
    parser.add_argument("--n", type=int, default=None,
                        help="Cap the number of sentences evaluated per language "
                             "(default: use the full labeled test set for each). "
                             "Useful for a quick run under a tight time budget.")
    parser.add_argument("--method", type=str, default="filter", choices=["filter", "score"],
                        help="'filter' (default): OBJ if any extracted phrase passes "
                             "_is_checkable_phrase. 'score': OBJ if the top extracted "
                             "phrase's relevance score meets a threshold (see "
                             "--score-threshold / --tune-threshold-on).")
    parser.add_argument("--score-threshold", type=float, default=None,
                        help="Fixed relevance-score threshold for --method score. If "
                             "omitted, one is auto-tuned on --tune-threshold-on's dev set.")
    parser.add_argument("--tune-threshold-on", type=str, default="english",
                        choices=[l for l, spec in LANGUAGES.items() if spec["dev_file"]],
                        help="Which language's labeled DEV split to tune the score "
                             "threshold on, when --method score is used without an "
                             "explicit --score-threshold (default: english)")
    parser.add_argument("--tune-n", type=int, default=None,
                        help="Cap rows used for threshold tuning (default: full dev set)")
    parser.add_argument("--plot", action="store_true",
                        help="After running, also generate comparison plots. Requires "
                             "BOTH a filter-method and score-method results file to "
                             "already exist (run both methods first, or use --plot-only "
                             "on existing JSON files).")
    parser.add_argument("--plot-only", action="store_true",
                        help="Skip running any evaluation — just generate plots from "
                             "existing --filter-json / --score-json result files.")
    parser.add_argument("--filter-json", type=str, default=None,
                        help="Path to an existing filter-method results JSON "
                             "(default: auto-locate subjectivity_eval_results_filter.json "
                             "in the Multilingual Eval stage folder)")
    parser.add_argument("--score-json", type=str, default=None,
                        help="Path to an existing score-method results JSON "
                             "(default: auto-locate subjectivity_eval_results_score.json "
                             "in the Multilingual Eval stage folder)")
    args = parser.parse_args()

    def _default_out_dir() -> Path:
        for p in STAGE_1_ROOT.iterdir():
            if p.is_dir() and p.name.endswith("Multilingual Eval"):
                return p
        return STAGE_1_ROOT / "10. Multilingual Eval"

    def _resolve_json(explicit: str | None, method: str) -> Path:
        if explicit:
            return Path(explicit)
        return _default_out_dir() / f"subjectivity_eval_results_{method}.json"

    if args.plot_only:
        make_all_plots(
            _resolve_json(args.filter_json, "filter"),
            _resolve_json(args.score_json, "score"),
            _default_out_dir(),
        )
        return None

    score_threshold = args.score_threshold
    tuning_info = None
    if args.method == "score" and score_threshold is None:
        tuning_info = tune_threshold(args.tune_threshold_on, n=args.tune_n)
        score_threshold = tuning_info["threshold"]

    results = run(args.languages, args.n, method=args.method, score_threshold=score_threshold)

    if tuning_info is not None:
        results["_threshold_tuning"] = tuning_info

    if args.plot:
        make_all_plots(
            _resolve_json(args.filter_json, "filter"),
            _resolve_json(args.score_json, "score"),
            _default_out_dir(),
        )

    return results


if __name__ == "__main__":
    main()
