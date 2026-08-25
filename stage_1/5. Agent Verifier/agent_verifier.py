import json
import os
import sys
from pathlib import Path
from typing import Optional

import requests

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C

CACHE_PATH = C.STAGE_DIRS["verifier"] / "data" / "query_cache.json"

GOOGLE_FC_API_KEY = os.environ.get("GOOGLE_FC_API_KEY", C.GOOGLE_FC_API_KEY)

GOOGLE_FC_URL         = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
WIKIPEDIA_SUMMARY_URL = "https://{lang}.wikipedia.org/api/rest_v1/page/summary/{title}"
WIKIPEDIA_SEARCH_URL  = "https://{lang}.wikipedia.org/w/api.php"

SOURCE_WEIGHTS: dict[str, float] = {
    "google_factcheck":  0.7,
    "wikipedia":         0.3,
}


class AgentVerifier:
    def __init__(self, use_agent: bool = False, agent_model: str = "llama3.2:3b"):
        self._session = requests.Session()
        self._session.headers.update({
            "User-Agent": (
                "FakedditVerificationPipeline/1.0 "
                "(MSc Dissertation research project, MTU) requests-python"
            )
        })

        self.use_agent   = use_agent
        self._agent_model = agent_model
        self._agent_executor = None   # lazily built on first use, same pattern as topic_extraction.py's model loading
        self._cache: dict = self._load_cache()
        self._cache_dirty_count = 0

    @staticmethod
    def _load_cache() -> dict:
        if CACHE_PATH.exists():
            try:
                with open(CACHE_PATH) as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                # A corrupted/partially-written cache file should degrade to
                # "start fresh", never crash a batch run.
                return {"google_factcheck": {}, "wikipedia": {}}
        return {"google_factcheck": {}, "wikipedia": {}}

    def save_cache(self) -> None:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_PATH, "w") as f:
            json.dump(self._cache, f)
        self._cache_dirty_count = 0

    def _cache_key(self, phrase: str) -> str:
        return phrase.strip().lower()

    def _build_agent_executor(self):
        if self._agent_executor is not None:
            return

        from langchain.agents import AgentExecutor, create_react_agent
        from langchain.tools import Tool
        from langchain_core.prompts import PromptTemplate
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=self._agent_model, temperature=0)

        tools = [
            Tool(
                name="google_fact_check",
                func=lambda phrase: str(self._query_google_factcheck(phrase)),
                description=(
                    "Search Google Fact Check Tools for an existing human "
                    "fact-checker verdict on a claim phrase. Returns a dict "
                    "with 'score' (0=false, 1=true, 0.5=ambiguous/no match) "
                    "and 'evidence' (the verdict text), or 'None' if no "
                    "fact-check was found for this phrase."
                ),
            ),
            Tool(
                name="wikipedia_lookup",
                func=lambda phrase: str(self._query_wikipedia(phrase)),
                description=(
                    "Check Wikipedia for background corroboration that a "
                    "topic exists. Returns a dict with 'score' (0.6-0.7 if "
                    "found, indicating the topic is real/documented — NOT "
                    "confirmation the specific claim is true) and "
                    "'evidence', or 'None' if nothing was found."
                ),
            ),
        ]

        prompt = PromptTemplate.from_template(
            "You are deciding which verification sources are worth querying "
            "for a claim, to avoid wasting API calls on redundant checks.\n\n"
            "You have access to these tools:\n{tools}\n\n"
            "Tool names: {tool_names}\n\n"
            "Rules:\n"
            "1. Always call google_fact_check first.\n"
            "2. Only call wikipedia_lookup if google_fact_check found "
            "NOTHING (returned None) or returned an ambiguous verdict "
            "(score exactly 0.5). If Google already found a confident "
            "true or false verdict (score 0.0 or 1.0), do NOT call "
            "wikipedia_lookup — it would add no useful information.\n"
            "3. After using the necessary tools, give your Final Answer as "
            "exactly the tool result(s) you gathered, nothing else.\n\n"
            "Claim to verify: {input}\n\n"
            "{agent_scratchpad}"
        )

        agent = create_react_agent(llm, tools, prompt)
        self._agent_executor = AgentExecutor(
            agent=agent, tools=tools, max_iterations=3,
            handle_parsing_errors=True,   # WHY: an LLM formatting slip
            # should degrade to a stopped agent run, not crash the batch —
            # same graceful-fallback contract every other source follows.
        )

    def _verify_with_agent(self, topic) -> None:
        try:
            self._build_agent_executor()
            self._agent_executor.invoke({"input": topic.phrase})
            responses: dict[str, dict] = {}
            topic.check_worthy = self._is_checkable_phrase(topic.phrase)
            if not topic.check_worthy:
                self._finalize_from_responses(topic, responses)
                return

            gfc = self._query_google_factcheck(topic.phrase)
            if gfc is not None:
                responses["google_factcheck"] = gfc
                if gfc["score"] in (0.0, 1.0):
                    # Agent's rule 2: confident Google verdict → skip Wikipedia
                    self._finalize_from_responses(topic, responses)
                    return

            wiki = self._query_wikipedia(topic.phrase)
            if wiki is not None:
                responses["wikipedia"] = wiki

            self._finalize_from_responses(topic, responses)

        except Exception:
            self._verify_deterministic(topic)

    def _finalize_from_responses(self, topic, responses: dict) -> None:
        """Shared aggregation logic used by both agent and deterministic paths."""
        if not responses:
            topic.verify_score = C.ABSTAIN_SCORE
            topic.verified = False
            topic.evidence = []
            return

        total_weight = sum(SOURCE_WEIGHTS[src] for src in responses)
        topic.verify_score = sum(
            SOURCE_WEIGHTS[src] * resp["score"] for src, resp in responses.items()
        ) / total_weight
        topic.evidence = [resp["evidence"] for resp in responses.values()]
        topic.verified = True

    # ── Google Fact Check (unchanged) ────────────────────────────────────

    def _query_google_factcheck(self, phrase: str) -> Optional[dict]:
        key = self._cache_key(phrase)
        bucket = self._cache.setdefault("google_factcheck", {})
        if key in bucket:
            return bucket[key]

        result = self._query_google_factcheck_uncached(phrase)
        bucket[key] = result
        self._cache_dirty_count += 1
        return result

    def _query_google_factcheck_uncached(self, phrase: str) -> Optional[dict]:
        if not GOOGLE_FC_API_KEY:
            return None
        try:
            resp = self._session.get(
                GOOGLE_FC_URL,
                params={
                    "query": phrase, "key": GOOGLE_FC_API_KEY, "pageSize": 3,
                    "languageCode": "en-US",
                },
                timeout=C.AGENT_TIMEOUT_SEC,
            )
            resp.raise_for_status()
            data   = resp.json()
            claims = data.get("claims", [])
            if not claims:
                return None

            reviews = claims[0].get("claimReview", [])
            if not reviews:
                return None
            review = reviews[0]
            review_lang = (review.get("languageCode") or "").lower()
            if review_lang and not review_lang.startswith("en"):
                return None

            rating = (review.get("textualRating") or "").lower()

            score = self._rating_to_score(rating)

            publisher = review.get("publisher", {}).get("name", "unknown source")
            return {
                "score":    score,
                "evidence": f"Google Fact Check verdict: \"{rating}\" ({publisher})",
            }
        except Exception:
            return None

    # ── Wikipedia (unchanged) ────────────────────────────────────────────

    def _query_wikipedia(self, phrase: str) -> Optional[dict]:
        key = self._cache_key(phrase)
        bucket = self._cache.setdefault("wikipedia", {})
        if key in bucket:
            return bucket[key]

        result = self._query_wikipedia_uncached(phrase)
        bucket[key] = result
        self._cache_dirty_count += 1
        return result

    def _query_wikipedia_uncached(self, phrase: str) -> Optional[dict]:
        try:
            resp = self._session.get(
                WIKIPEDIA_SUMMARY_URL.format(
                    lang=C.WIKIPEDIA_LANG, title=phrase.replace(" ", "_")
                ),
                timeout=C.AGENT_TIMEOUT_SEC,
            )
            if resp.status_code == 200:
                data    = resp.json()
                extract = ". ".join(data.get("extract", "").split(". ")[: C.MAX_WIKI_SENTENCES])
                return {
                    "score":    C.WIKIPEDIA_PAGE_MATCH_SCORE,
                    "evidence": (
                        f"Wikipedia page match (entity confirmation only, "
                        f"not claim verification): {extract}"
                    ),
                }

            resp = self._session.get(
                WIKIPEDIA_SEARCH_URL.format(lang=C.WIKIPEDIA_LANG),
                params={
                    "action": "query", "list": "search", "srsearch": phrase,
                    "format": "json", "srlimit": 1,
                },
                timeout=C.AGENT_TIMEOUT_SEC,
            )
            resp.raise_for_status()
            results = resp.json().get("query", {}).get("search", [])
            if not results:
                return None

            snippet = (
                results[0].get("snippet", "")
                .replace('<span class="searchmatch">', "")
                .replace("</span>", "")
            )

            return {
                "score":    C.WIKIPEDIA_SEARCH_SNIPPET_SCORE,
                "evidence": (
                    f"Wikipedia search snippet (entity confirmation only, "
                    f"not claim verification): {snippet}"
                ),
            }
        except Exception:
            return None

    # ── main verification entry point ────────────────────────────────────

    def verify_topics(self, topics: list) -> list:
        for topic in topics:
            if self.use_agent:
                self._verify_with_agent(topic)
            else:
                self._verify_deterministic(topic)

        return topics

    _NEGATION_CUES = (
        "not ", "n't ", "no longer ", "never ", "isn't ", "wasn't ",
        "aren't ", "weren't ", "isnt ", "wasnt ",
    )

    @classmethod
    def _rating_to_score(cls, rating: str) -> float:
        TRUE_TERMS  = ("true", "correct", "accurate")
        FALSE_TERMS = ("false", "misleading", "incorrect")

        def _is_negated(term: str) -> Optional[bool]:
            idx = rating.find(term)
            if idx == -1:
                return None
            window = rating[max(0, idx - 20):idx]
            return any(cue in window for cue in cls._NEGATION_CUES)

        for term in FALSE_TERMS:
            negated = _is_negated(term)
            if negated is not None:
                return 1.0 if negated else 0.0
        for term in TRUE_TERMS:
            negated = _is_negated(term)
            if negated is not None:
                return 0.0 if negated else 1.0
        return 0.5   # ambiguous verdict language — neither list matched

    _GENERIC_SINGLE_WORDS = frozenset({
        "day", "days", "week", "weeks", "year", "years", "time", "times",
        "band", "half", "account", "teachers", "plan", "poll", "group",
        "people", "man", "woman", "men", "women", "thing", "things",
        "way", "ways", "part", "parts", "point", "points", "case", "cases",
    })

    @classmethod
    def _is_checkable_phrase(cls, phrase: str) -> bool:
        cleaned = phrase.strip().lower()
        if len(cleaned) < 4:
            return False
        if " " not in cleaned and cleaned in cls._GENERIC_SINGLE_WORDS:
            return False
        return True

    def _verify_deterministic(self, topic) -> None:
        topic.check_worthy = self._is_checkable_phrase(topic.phrase)

        if not topic.check_worthy:
            self._finalize_from_responses(topic, {})
            return

        responses: dict[str, dict] = {}

        gfc = self._query_google_factcheck(topic.phrase)
        if gfc is not None:
            responses["google_factcheck"] = gfc
        else:
            wiki = self._query_wikipedia(topic.phrase)
            if wiki is not None:
                responses["wikipedia"] = wiki

        self._finalize_from_responses(topic, responses)


# ── quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent / "3. Topic Extraction"))
    sys.path.insert(0, str(Path(__file__).parent.parent / "4. Position Ranking"))
    from topic_extraction import TopicExtractor
    from position_ranking import rank_topics

    sample = (
        "NASA confirms water ice found on the Moon's south pole\n\n"
        "Scientists at NASA announced today that significant deposits of water ice "
        "have been confirmed at the lunar south pole using data from the SOFIA "
        "airborne observatory."
    )

    extractor  = TopicExtractor()
    candidates = extractor.extract(sample)
    topics     = rank_topics(sample, candidates)

    verifier = AgentVerifier()
    topics   = verifier.verify_topics(topics)

    print(f"\nVerified {len(topics)} topics:\n{'─'*55}")
    for i, t in enumerate(topics, 1):
        print(
            f"  {i}. [{t.position:<14}] {t.phrase:<32} "
            f"verify={t.verify_score:.3f}  evidence_count={len(t.evidence)}"
        )
    if not GOOGLE_FC_API_KEY:
        print(
            "\n(No GOOGLE_FC_API_KEY set — that source is skipped above. "
            "Wikipedia-only results are expected until a real key is "
            "configured.)"
        )
