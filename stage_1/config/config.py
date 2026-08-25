from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional


#try:
#    import google.colab  # noqa: F401
  #  PROJECT_ROOT: Path = Path("/content/drive/MyDrive/FakedditNew")
#except ImportError:
 #   PROJECT_ROOT: Path = Path("/Users/ridmiekanayake/Desktop/FakedditNew")

#


PROJECT_ROOT: Path = Path("/Users/ridmiekanayake/Desktop/FakedditNew")

# ─────────────────────────────────────────────────────────────────────────────
#  PATHS  — CONFIG_DIR is the single anchor; everything else derives from it
# ─────────────────────────────────────────────────────────────────────────────

CONFIG_DIR: Path = Path(__file__).parent          # stage_1/config/
BASE_DIR:   Path = CONFIG_DIR.parent              # stage_1/

STAGE_DIRS: dict[str, Path] = {
    "config":      BASE_DIR / "config",
    "cleaning":    BASE_DIR / "1. Preprocessing",
    "eda":         BASE_DIR / "2. EDA",
    "topic":       BASE_DIR / "3. Topic Extraction",
    "ranking":     BASE_DIR / "4. Position Ranking",
    "verifier":    BASE_DIR / "5. Agent Verifier",
    "trust":       BASE_DIR / "6. Trust Score",
    "calibration": BASE_DIR / "7. Calibration",
    "pipeline":    BASE_DIR / "8. Run Pipeline",
    "evaluation":  BASE_DIR / "9. Evaluate",
}

# ── Output file paths ──────────────────────────────────────────────────────

FAKEDDIT_CLEAN: Path = STAGE_DIRS["cleaning"] / "data" / "fakeddit_clean.parquet"
ANCHORS_PATH:   Path = STAGE_DIRS["cleaning"] / "data" / "verified_anchors.parquet"

# ── Input data ────────────────────────────────────────────────────────────────
#FAKEDDIT_TSV: Path = PROJECT_ROOT / "reference" / "all_samples" / "non_genre_train.tsv"
FAKEDDIT_TSV: Path = PROJECT_ROOT / "reference" / "all_samples" / "genre_split_TEST_official.tsv"


# ─────────────────────────────────────────────────────────────────────────────
#  DIRECTORY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def ensure_stage_dirs(stage_key: str) -> dict[str, Path]:
    if stage_key not in STAGE_DIRS:
        raise KeyError(
            f"Unknown stage '{stage_key}'. "
            f"Valid keys: {list(STAGE_DIRS.keys())}"
        )

    stage_path = STAGE_DIRS[stage_key]
    dirs: dict[str, Path] = {
        "path":        stage_path,
        "data":        stage_path / "data"
        
    }

    for name, directory in dirs.items():
        if name != "path":
            directory.mkdir(parents=True, exist_ok=True)
    return dirs


# ─────────────────────────────────────────────────────────────────────────────
#  DATA SETTINGS
#  USED BY: EDA (MIN_TEXT_LEN, SUBSAMPLE_N, RANDOM_SEED)
#           Preprocessing (all of these)
# ─────────────────────────────────────────────────────────────────────────────

SUBSAMPLE_N: Optional[int] = None   #  EDA + Preprocessing

TEST_SPLIT:   float = 0.20            # Preprocessing (train/val/test split)
VAL_SPLIT:    float = 0.20            # Preprocessing
RANDOM_SEED:  int   = 42              # EDA + Preprocessing (reproducibility)
MIN_TEXT_LEN: int   = 5               # EDA + Preprocessing (row filtering)


# ─────────────────────────────────────────────────────────────────────────────
#  EVALUATION STAGE OUTPUT DIRECTORY
# ─────────────────────────────────────────────────────────────────────────────

RESULTS_DIR: Path = STAGE_DIRS["evaluation"] / "results"       # calibration.py (default), evaluate.py (fallback only)


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL IDENTIFIERS
#  USED BY: topic_extraction.py (KEYBERT_MODEL)
# ─────────────────────────────────────────────────────────────────────────────

KEYBERT_MODEL: str = "paraphrase-multilingual-mpnet-base-v2"      # topic_extraction.py (Stage 1)


# ─────────────────────────────────────────────────────────────────────────────
#  STAGE 1 — TOPIC EXTRACTION SETTINGS
#  USED BY: models/topic_extraction.py
# ─────────────────────────────────────────────────────────────────────────────

TOP_K_TOPICS:          int   = 5             # how many ranked topics to keep per article
KEYPHRASE_NGRAM_RANGE: tuple = (1, 3)        # fallback n-gram range if vectorizer fails
DIVERSITY:             float = 0.5           # MMR diversity filter strength (0.3-0.7 typical range;
ENTITY_BOOST_FACTOR:   float = 1.2           # topic_extraction.py (Stage 1 entity boosting)


# ─────────────────────────────────────────────────────────────────────────────
#  STAGE 2 — POSITION-WEIGHTED RANKING SETTINGS
#  USED BY: models/position_ranking.py
# ─────────────────────────────────────────────────────────────────────────────

_RAW_POSITION_WEIGHTS: dict[str, float] = {
    "title":          2.0,
    "first_sentence": 1.5,
    "first_para":     1.2,
    "body":           1.0,
}
_position_weight_sum: float = sum(_RAW_POSITION_WEIGHTS.values())

POSITION_WEIGHTS: dict[str, float] = {
    zone: weight / _position_weight_sum
    for zone, weight in _RAW_POSITION_WEIGHTS.items()
}
# Resulting normalized values (sum to 1.0):
#   title:          0.350877...
#   first_sentence: 0.263158...
#   first_para:     0.210526...
#   body:           0.175439...


# ─────────────────────────────────────────────────────────────────────────────
#  STAGE 3 — AGENTIC VERIFICATION SETTINGS
#  USED BY: agents/agent_verifier.py
# ─────────────────────────────────────────────────────────────────────────────

GOOGLE_FC_API_KEY:   str   = ""    # set via environment variable — DO NOT hardcode a real key here
WIKIPEDIA_LANG:      str   = "en"
AGENT_TIMEOUT_SEC:   int   = 10
MAX_WIKI_SENTENCES:  int   = 5
ABSTAIN_SCORE:        float = 0.5   # score assigned when no source returns a verdict

# ─────────────────────────────────────────────────────────────────────────────
#  STANCE-AWARE TRUST SCORING SETTINGS
#  USED BY: trust_score.py, run_pipeline.py, calibration.py, evaluate.py
# ─────────────────────────────────────────────────────────────────────────────

# Available modes:
#   "none" — disable stance correction
#   "hard" — fully invert a refuted verification score (1 - score)
#   "soft" — confidence-weighted partial correction (recommended)
STANCE_MODE: str = "soft"
STANCE_MAX_CORRECTION: float = 0.50
STANCE_MIN_PROB: float = 0.45
STANCE_MIN_MARGIN: float = 0.15
STANCE_SCOPE: str = "central_topic"
UNVERIFIED_HANDLING: str = "abstain"
AGGREGATION_MODE: str = "weighted_mean"
WIKIPEDIA_PAGE_MATCH_SCORE: float = 0.55       # exact page match (was 0.7)
WIKIPEDIA_SEARCH_SNIPPET_SCORE: float = 0.52   # generic search snippet (was 0.6)

# ─────────────────────────────────────────────────────────────────────────────
#  CALIBRATION & EVALUATION SETTINGS
#  USED BY: calibration.py (TEMP_INIT, N_BINS), evaluate.py (METRICS)
# ─────────────────────────────────────────────────────────────────────────────

N_BINS:    int   = 10    # calibration.py (ECE / reliability diagram bins)
TEMP_INIT: float = 1.5   # calibration.py (initial temperature scaler value)

METRICS: list[str] = [
    "accuracy",
    "f1_macro",
    "precision_macro",
    "recall_macro",
    "roc_auc",
]

# ─────────────────────────────────────────────────────────────────────────────
#  SEMANTIC VALIDATION SETTINGS — entailment check (#4), relation
#  USED BY: entailment_check.py, relation_classifier.py, genre_classifier.py
# ─────────────────────────────────────────────────────────────────────────────

ZERO_SHOT_NLI_MODEL: str = "facebook/bart-large-mnli"
USE_ENTAILMENT_CHECK: bool = False
ENTAILMENT_MIN_CONFIDENCE: float = 0.55   # below this, treat as neutral/abstain
RELATION_MODE: str = "none"
RELATION_MIN_CONFIDENCE: float = 0.50
GENRE_MODE: str = "none"
GENRE_MIN_CONFIDENCE: float = 0.50

# ─────────────────────────────────────────────────────────────────────────────
#  LEARNED META-CLASSIFIER (#10)
#  USED BY: meta_classifier.py
# ─────────────────────────────────────────────────────────────────────────────
META_CLASSIFIER_PATH: Path = STAGE_DIRS["trust"] / "data" / "meta_classifier.joblib"

# ─────────────────────────────────────────────────────────────────────────────
#  HYBRID TEXT+VERIFICATION EXPERIMENT (#11) — DELIBERATELY SEPARATE FROM
#  THE CORE PIPELINE. NOT imported by run_pipeline.py, agent_verifier.py,
#  or trust_score.py. Only hybrid_experiment.py itself reads these.
# ─────────────────────────────────────────────────────────────────────────────
HYBRID_TEXT_MODEL: str = "hamzab/roberta-fake-news-classification"  # off-the-shelf, not project-trained
HYBRID_ALPHA: float = 0.5   # weight on the off-the-shelf text classifier's probability
HYBRID_BETA:  float = 0.5   # weight on the pipeline's own evidence-based trust probability
