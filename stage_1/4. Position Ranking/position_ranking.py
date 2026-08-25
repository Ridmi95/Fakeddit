import re
import string
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C


@dataclass
class Topic:
    phrase:         str
    relevance:      float          # raw KeyBERT cosine score (Stage 1 output)
    position:       str            # "title" | "first_sentence" | "first_para" | "body"
    weighted_score: float = 0.0    # relevance × position weight (set after init)
    verify_score:   Optional[float] = None   # filled later by agent_verifier.py
    evidence:       list[str]      = field(default_factory=list)
    source_sentence: str           = ""
    verified:       bool           = False
    check_worthy:   Optional[bool] = None
    def __post_init__(self):
        weight = C.POSITION_WEIGHTS.get(self.position, C.POSITION_WEIGHTS["body"])
        self.weighted_score = self.relevance * weight


# ── text segmentation ─────────────────────────────────────────────────────────

def _segment(text: str) -> tuple[dict, list[str]]:
    lines = text.split("\n", 1)
    has_title = len(lines) > 1 and len(lines[0]) < 120
    title_text = lines[0].strip() if has_title else ""
    body_text  = lines[1].strip() if has_title else text.strip()

    body_sentences = re.split(r"(?<=[.!?])\s+", body_text) if body_text else []
    sentences = ([title_text] if title_text else []) + body_sentences

    zones = {
        "title":          set(),
        "first_sentence": set(),
        "first_para":     set(),
        "body":           set(),
    }

    if title_text:
        zones["title"] = set(title_text.lower().split())

    if body_sentences:
        zones["first_sentence"] = set(body_sentences[0].lower().split())
    first_para_text = " ".join(body_sentences[:3])
    zones["first_para"] = set(first_para_text.lower().split())

    zones["body"] = set(text.lower().split())
    return zones, sentences


def _phrase_sentence(phrase: str, sentences: list[str]) -> str:
    def _clean_words(s: str) -> set:
        return {w.strip(string.punctuation) for w in s.lower().split()}

    words = _clean_words(phrase)
    for sentence in sentences:
        sentence_words = _clean_words(sentence)
        if words.issubset(sentence_words):
            return sentence.strip()
    return ""


def _phrase_position(phrase: str, zones: dict) -> str:
    words = set(phrase.lower().split())
    priority = ["title", "first_sentence", "first_para", "body"]
    for zone in priority:
        if words.issubset(zones[zone]):
            return zone
    return "body"   # default: every word is guaranteed to be in body


# ── main ranking entry point ───────────────────────────────────────────────────

def rank_topics(
    text: str,
    candidates: list[tuple[str, float]],
    top_k: int = C.TOP_K_TOPICS,
) -> list[Topic]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if not candidates:
        return []

    zones, sentences = _segment(text)
    topics = [
        Topic(
            phrase=phrase,
            relevance=relevance,
            position=_phrase_position(phrase, zones),
            source_sentence=_phrase_sentence(phrase, sentences),
        )
        for phrase, relevance in candidates
    ]
    topics.sort(key=lambda t: t.weighted_score, reverse=True)
    return topics[:top_k]


# ── quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent / "3. Topic Extraction"))
    from topic_extraction import TopicExtractor

    sample = (
        "NASA confirms water ice found on the Moon's south pole\n\n"
        "Scientists at NASA announced today that significant deposits of water ice "
        "have been confirmed at the lunar south pole using data from the SOFIA "
        "airborne observatory.  The discovery could support future crewed missions "
        "to the Moon and eventual permanent habitation.  The water is trapped in "
        "permanently shadowed craters where temperatures never exceed -163 Celsius."
    )

    extractor  = TopicExtractor()
    candidates = extractor.extract(sample)
    topics     = rank_topics(sample, candidates)

    print(f"\nRanked {len(topics)} topics (position-weighted, normalized):\n{'─'*55}")
    for i, t in enumerate(topics, 1):
        print(
            f"  {i}. [{t.position:<14}] {t.phrase:<32} "
            f"rel={t.relevance:.3f}  weighted={t.weighted_score:.3f}"
        )
        print(f"       source_sentence: {t.source_sentence or '(no match found)'}")
