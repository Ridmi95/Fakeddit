import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C

STAGE_1_ROOT = Path(__file__).parent.parent


# WHY these follow the same getattr(C, ..., default) pattern: this file
# must keep working, unchanged, against an older config.py that predates
# these flags — same backward-compatible contract already established
# for everything else in this module.
UNVERIFIED_HANDLING = getattr(C, "UNVERIFIED_HANDLING", "abstain")
AGGREGATION_MODE = getattr(C, "AGGREGATION_MODE", "weighted_mean")


def compute_trust_score(
    topics: list,
    unverified_handling: str = UNVERIFIED_HANDLING,
    aggregation_mode: str = AGGREGATION_MODE,
) -> dict:
    """
    Aggregate topics into an article-level trust_pct and coverage_rate.

    WHY unverified_handling / aggregation_mode both default to this
    module's own constants (in turn defaulting to the original,
    already-evidenced behaviour — "abstain", "weighted_mean"): each is
    an ABLATION OPTION, not a replacement for the tested default. Each
    is meant to be run side-by-side against the default on the same
    val/test split — see each flag's own WHY note in config.py for the
    specific, evidenced reasoning behind why the default is what it is,
    and what the alternative tests.

    WHY gatekept topics (check_worthy == False) are EXCLUDED from the
    trust_pct calculation entirely (DESIGN CHANGE — see the WHY note on
    Topic.check_worthy in position_ranking.py for the full reasoning):
    a topic that was never a genuine checkable claim in the first place
    ("the way the ice formed") isn't evidence of anything — including it
    at ABSTAIN_SCORE (0.5) only dilutes whatever real signal exists from
    the article's genuinely checkable claims. In real batch runs, roughly
    84% of extracted topics turned out to be non-check-worthy fragments —
    with the old scheme, that meant trust_pct for nearly every article
    converged toward 50% regardless of what the checkable minority of
    topics actually said, since 4 of 5 topics per article were typically
    anchored at the neutral abstain value. Excluding them lets trust_pct
    actually reflect the checkable content of the article, rather than
    being swamped by topics that were never claims to begin with.

    Topics that WERE check-worthy but got no source response (a genuine
    "we don't know") still count at ABSTAIN_SCORE — that's real
    uncertainty about a real claim, conceptually different from "this
    was never a claim at all", and is correctly included.
    """

    if unverified_handling not in {"abstain", "exclude"}:
        raise ValueError("unverified_handling must be one of: 'abstain', 'exclude'")
    if aggregation_mode not in {"weighted_mean", "mean_min_coverage"}:
        raise ValueError("aggregation_mode must be one of: 'weighted_mean', 'mean_min_coverage'")

    if not topics:
        return {
            "trust_pct": None, "coverage_rate": None, "topic_breakdown": [],
            "unverified_handling": unverified_handling,
            "aggregation_mode": aggregation_mode,
        }

    # WHY getattr(t, "check_worthy", True) defaults to True (include the
    # topic), not False: this keeps behaviour safe/backward-compatible if
    # this function is ever called with older Topic objects that predate
    # the check_worthy field — better to include a topic than silently
    # drop it due to a missing attribute.
    scoreable_topics = [t for t in topics if getattr(t, "check_worthy", True) is not False]

    adjusted_topic_scores: dict[int, float | None] = {}
    included_in_trust: dict[int, bool] = {}

    if not scoreable_topics:
        # WHY None here, not 50%: if EVERY extracted topic was gatekept as
        # not check-worthy, there is nothing checkable in this article at
        # all — reporting a numeric trust_pct (even 50%) would imply a
        # real assessment was made, when actually nothing was assessable.
        # This mirrors the `if not topics` case above — same honesty
        # principle, just discovered one stage later.
        trust_pct = None
    else:
        # WHY this second filter (ABLATION: unverified_handling ==
        # "exclude"): the default ("abstain") keeps every checkable topic,
        # including ones that got no verification response, at
        # ABSTAIN_SCORE — see this function's own docstring for why that's
        # genuine uncertainty, not evidence of falsehood. "exclude" tests
        # dropping those topics too, the same way non-checkable topics
        # already are, in case genuine uncertainty is ALSO diluting
        # trust_pct toward 50% in practice, not just junk fragments.
        if unverified_handling == "exclude":
            trust_topics = [
                t for t in scoreable_topics
                if getattr(t, "verified", False) and t.verify_score is not None
            ]
        else:
            trust_topics = scoreable_topics

        if not trust_topics:
            # Every checkable topic in this article was, in principle,
            # a real claim — but under "exclude" mode, none of them
            # actually got a verification response, so there's nothing
            # left to average. Same honesty principle as the two cases
            # above: report None, not a numeric score nothing supports.
            trust_pct = None
        else:
            total_importance = sum(t.weighted_score for t in trust_topics)
            if total_importance <= 0:
                importance = [1.0 / len(trust_topics)] * len(trust_topics)
            else:
                importance = [t.weighted_score / total_importance for t in trust_topics]

            adjusted_scores = []
            for t in trust_topics:
                raw_score = t.verify_score if t.verify_score is not None else C.ABSTAIN_SCORE
                adjusted_topic_scores[id(t)] = raw_score
                included_in_trust[id(t)] = True
                adjusted_scores.append(raw_score)

            weighted_mean = sum(imp * score for imp, score in zip(importance, adjusted_scores))

            if aggregation_mode == "weighted_mean":
                trust_fraction = weighted_mean
            else:
                # ABLATION: "mean_min_coverage" — rewards articles where
                # EVERY checkable claim holds up, not just the average,
                # and factors in how much of the article could actually be
                # verified. A single confidently-false central claim
                # pulls this down more than a plain mean would, since
                # weighted_minimum reflects the worst adjusted score
                # directly rather than letting it be diluted by several
                # weakly-true minor claims.
                weighted_minimum = min(adjusted_scores)
                verified_coverage = (
                    sum(1 for t in trust_topics if getattr(t, "verified", False))
                    / len(trust_topics)
                )
                trust_fraction = (
                    0.50 * weighted_mean
                    + 0.30 * weighted_minimum
                    + 0.20 * verified_coverage
                )

            trust_pct = round(trust_fraction * 100, 1)

    # WHY "covered" is defined via t.verified rather than evidence being
    # non-empty: since agent_verifier.py's check-worthiness gatekeeping
    # (SOURCE_WEIGHTS / CHECK_WORTHINESS_THRESHOLD), a topic that was
    # correctly skipped for not being check-worthy still gets a non-empty
    # EXPLANATORY evidence note (e.g. "Not check-worthy — skipped"), which
    # is not genuine verification evidence. Using evidence-emptiness here
    # would incorrectly count every gatekept topic as "covered" simply
    # because it has a note attached. t.verified is only set True in
    # agent_verifier.py when a real source (Google Fact Check or
    # Wikipedia) actually responded with something to weigh — getattr(...,
    # False) is used defensively in case an older Topic object without
    # this attribute is ever passed in.
    #
    # WHY coverage_rate is still computed over ALL topics (not just
    # scoreable_topics): coverage answers "of everything extracted, how
    # much did we actually verify" — a different, broader question from
    # trust_pct's "of what's checkable, how trustworthy is it". Narrowing
    # the denominator here would make coverage_rate artificially high by
    # only counting topics that were already known to be checkable.
    n_covered     = sum(1 for t in topics if getattr(t, "verified", False))
    coverage_rate = round(n_covered / len(topics), 3)

    topic_breakdown = [
        {
            "rank":           i + 1,
            "phrase":         t.phrase,
            "position":       t.position,
            "weighted_score": round(t.weighted_score, 3),
            "verify_score":   round(t.verify_score, 3) if t.verify_score is not None else None,
            "adjusted_score":  (round(adjusted_topic_scores[id(t)], 3)
                                if adjusted_topic_scores.get(id(t)) is not None else None),
            "check_worthy":   getattr(t, "check_worthy", None),
            "verified":       getattr(t, "verified", False),
            # WHY this field: with unverified_handling == "exclude",
            # a topic can be check_worthy AND verified=False AND still be
            # entirely absent from trust_pct — this makes that visible in
            # topic_breakdown instead of only being inferable indirectly.
            "included_in_trust_pct": included_in_trust.get(id(t), False),
            "evidence_count": len(t.evidence),
            "evidence":       t.evidence,   # retrieved passages, for human review
        }
        for i, t in enumerate(topics)
    ]

    return {
        "trust_pct":       trust_pct,
        "coverage_rate":   coverage_rate,
        "topic_breakdown": topic_breakdown,
        "unverified_handling": unverified_handling,
        "aggregation_mode": aggregation_mode,
    }


# ── quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dataclasses import dataclass, field
    from typing import Optional

    @dataclass
    class _FakeTopic:
        phrase:         str
        weighted_score: float
        verify_score:   Optional[float]
        evidence:       list = field(default_factory=list)
        position:       str = "title"
        verified:       bool = False   # mirrors agent_verifier.py's gatekeeping flag
        check_worthy:   Optional[bool] = True   # mirrors agent_verifier.py's gate decision

    fake_topics = [
        _FakeTopic("first claim",  weighted_score=0.35, verify_score=0.9, evidence=["e1"], verified=True,  check_worthy=True),
        _FakeTopic("second claim", weighted_score=0.25, verify_score=0.4, evidence=["e2"], verified=True,  check_worthy=True),
        _FakeTopic("third claim",  weighted_score=0.15, verify_score=0.2, evidence=[],     verified=False, check_worthy=True),
        _FakeTopic("meme caption", weighted_score=0.25, verify_score=0.5, evidence=["Not check-worthy (score=0.01) — skipped..."],
                    verified=False, check_worthy=False),
    ]

    print("=== compute_trust_score (no stance correction — removed entirely) ===")
    result = compute_trust_score(fake_topics)
    print(f"\nTrust score: {result['trust_pct']}%  (computed over only the 3 check-worthy topics)")
    print(f"Coverage rate: {result['coverage_rate'] * 100:.0f}%  (computed over all 4 topics)")
    for t in result["topic_breakdown"]:
        print(
            f"  {t['rank']}. {t['phrase']:<15} verify={t['verify_score']}  "
            f"check_worthy={t['check_worthy']}  evidence_count={t['evidence_count']}"
        )
