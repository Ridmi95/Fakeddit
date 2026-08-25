# RESEARCH PIPELINE REVISION 2026-07-29: stance-aware aggregation integration.
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C

_STOPWORDS_ONLY_CHECK = {
    "the", "a", "an", "this", "that", "these", "those", "it", "its",
    "today", "now", "here", "there", "also", "just", "very", "so",
    "going", "getting", "new", "more", "most", "some", "any", "all",
}

_LEADING_STRIP_WORDS = {"the", "a", "an", "this", "that", "these", "those"}

_GENERIC_FILLER_PHRASES = {
    "today announced", "going forward", "new information",
    "more details", "further updates", "more information",
    "further details", "recent developments", "latest update",
    "breaking news", "developing story",
}


class TopicExtractor:

    def __init__(self, use_entity_boost: bool = False):
        self._model = None   # loaded on first call to extract()
        self._vectorizer_available = False   # set correctly in _load()
        self._use_entity_boost = use_entity_boost
        self._nlp = None            # spaCy pipeline, loaded lazily (only if boosting enabled)
        self._nlp_available = False

    def _load(self):
        if self._model is not None:
            return

        from keybert import KeyBERT

        self._KeyBERT = KeyBERT

        try:
            from keyphrase_vectorizers import KeyphraseCountVectorizer # type: ignore
            self._KeyphraseCountVec = KeyphraseCountVectorizer
            self._vectorizer_available = True
        except ImportError:
            self._KeyphraseCountVec    = None
            self._vectorizer_available = False

        from sentence_transformers import SentenceTransformer

        encoder     = SentenceTransformer(C.KEYBERT_MODEL)
        self._model = KeyBERT(model=encoder)

        if self._use_entity_boost:
            try:
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
                self._nlp_available = True
            except (ImportError, OSError):
                self._nlp = None
                self._nlp_available = False

    # ── text normalization (#2) ────────────────────────────────────────────

    @staticmethod
    def _normalize_text(text: str) -> str:
        if not text:
            return text
        text = re.sub(r"http\S+|www\.\S+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # ── candidate quality filter (#4) ──────────────────────────────────────

    def _is_low_quality(self, phrase: str) -> bool:
        words = phrase.lower().split()
        if not words:
            return True
        if all(w in _STOPWORDS_ONLY_CHECK for w in words):
            return True
        if phrase.lower() in _GENERIC_FILLER_PHRASES:
            return True

        if self._nlp_available:
            doc = self._nlp(phrase)
            if not any(t.pos_ in ("NOUN", "PROPN") for t in doc):
                return True

        return False

    @classmethod
    def _normalize_phrase(cls, phrase: str) -> str:
        phrase = re.sub(r"'s\b", "", phrase)          # possessive
        phrase = re.sub(r"\bof\s+the\b", "", phrase)   # "discovery of the water" -> "discovery water"
        phrase = re.sub(r"\bof\b", "", phrase)
        phrase = re.sub(r"\s+", " ", phrase).strip()

        words = phrase.split()
        while words and words[0].lower() in _LEADING_STRIP_WORDS:
            words = words[1:]
        return " ".join(words) if words else phrase

    # ── entity boosting (#5) ────────────────────────────────────────────────

    def _entity_spans(self, text: str) -> set[str]:
        if not self._nlp_available:
            return set()
        text = text.replace("[SEP]", " ")
        doc = self._nlp(text[:5000])   # cap length: NER cost scales with
                                       # text length; 5000 chars is far
                                       # beyond typical Fakeddit title/body
                                       # length, so this never truncates
                                       # real content in practice.
        return {ent.text.lower() for ent in doc.ents}

    def _apply_entity_boost(self, phrase: str, score: float, entity_spans: set[str]) -> float:
        import re
        phrase_lower = phrase.lower()
        for entity in entity_spans:
            pattern = r'\b' + re.escape(entity) + r'\b'
            if re.search(pattern, phrase_lower) or phrase_lower in entity:
                return min(1.0, score * C.ENTITY_BOOST_FACTOR)
        return score

    @staticmethod
    def _word_overlap_ratio(phrase_a: str, phrase_b: str) -> float:
        words_a = set(phrase_a.lower().split())
        words_b = set(phrase_b.lower().split())
        if not words_a or not words_b:
            return 0.0
        overlap = len(words_a & words_b)
        return overlap / min(len(words_a), len(words_b))

    def _suppress_near_duplicates(self, candidates: list[tuple[str, float]],
                                   threshold: float = 0.5) -> list[tuple[str, float]]:
        kept: list[tuple[str, float]] = []
        for phrase, score in candidates:
            is_duplicate = any(
                self._word_overlap_ratio(phrase, kept_phrase) >= threshold
                for kept_phrase, _ in kept
            )
            if not is_duplicate:
                kept.append((phrase, score))
        return kept

    # ── main extraction ───────────────────────────────────────────────────────

    def extract(self, text: str, top_k: int = C.TOP_K_TOPICS) -> list[tuple[str, float]]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        self._load()

        text = self._normalize_text(text)

        if not text or len(text.strip()) < 20:
            return []

        over_extract_n = top_k * 5

        if self._vectorizer_available:
            try:
                vectorizer = self._KeyphraseCountVec(stop_words="english")
                raw = self._model.extract_keywords(
                    text,
                    vectorizer=vectorizer,
                    top_n=over_extract_n,
                    use_mmr=True,
                    diversity=C.DIVERSITY,
                )
            except Exception:

                raw = self._model.extract_keywords(
                    text,
                    keyphrase_ngram_range=C.KEYPHRASE_NGRAM_RANGE,
                    top_n=over_extract_n,
                    use_mmr=True,
                    diversity=C.DIVERSITY,
                )
        else:

            raw = self._model.extract_keywords(
                text,
                keyphrase_ngram_range=C.KEYPHRASE_NGRAM_RANGE,
                top_n=over_extract_n,
                use_mmr=True,
                diversity=C.DIVERSITY,
            )

        entity_spans = self._entity_spans(text) if self._use_entity_boost else set()

        candidates: list[tuple[str, float]] = []
        seen = set()
        for phrase, score in raw:
            phrase = phrase.strip()
            if len(phrase) < 3 or phrase.lower() in seen:
                continue
            if self._is_low_quality(phrase):
                continue

            phrase = self._normalize_phrase(phrase)
            if len(phrase) < 3 or phrase.lower() in seen:
                continue

            score = self._apply_entity_boost(phrase, score, entity_spans)

            seen.add(phrase.lower())
            candidates.append((phrase, float(score)))

        candidates.sort(key=lambda c: c[1], reverse=True)
        candidates = self._suppress_near_duplicates(candidates)
        return candidates[:top_k * 3]   


# ── quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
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

    print(f"\nExtracted {len(candidates)} candidate phrases (no position weighting yet):\n{'─'*55}")
    for i, (phrase, score) in enumerate(candidates, 1):
        print(f"  {i}. {phrase:<40} relevance={score:.3f}")
