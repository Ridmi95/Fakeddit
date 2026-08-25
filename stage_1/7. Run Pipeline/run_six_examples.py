import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_pipeline import run  # reuses the exact same Stage 1-4 pipeline


EXAMPLES = [
    # ── REAL #1 ──────────────────────────────────────────────────────
    {
        "row_id": "manual_real_01",
        "true_label": 1,  # real
        "category": "real",
        "source_note": "Good Good Good, 'Good News This Week: August 8, 2026' (goodgoodgood.co)",
        "text": (
            "Germany reached a historic milestone in its clean energy transition in "
            "July 2026, feeding a record 12 billion kilowatt-hours of solar electricity "
            "into the public power grid in a single month. An analysis noted that the "
            "actual volume of solar power generated was even higher, since electricity "
            "consumed on-site is not included in public grid statistics. Average midday "
            "solar power output exceeded 40,000 megawatts, displacing a significant "
            "amount of electricity that would otherwise have come from coal- and "
            "gas-fired power plants. The milestone underscores the country's rapid "
            "expansion of solar power generation capacity over the past several years, "
            "as Germany continues to phase out fossil fuel and nuclear electricity "
            "generation in favour of renewable sources."
        ),
    },

    # ── REAL #2 ──────────────────────────────────────────────────────
    {
        "row_id": "manual_real_02",
        "true_label": 1,  # real
        "category": "real",
        "source_note": "Positive News, 'What went right this week' (positive.news, Aug 14 2026), citing INPE satellite data",
        "text": (
            "Deforestation alerts in the Brazilian Amazon have fallen to their lowest "
            "level in 13 years, according to new satellite data released this month. "
            "Brazil's National Institute for Space Research, known as INPE, detected "
            "deforestation alerts covering 2,874 square kilometres in the 12 months "
            "ending July 31, 2026. That figure is down by more than a third compared "
            "with the previous 12-month period, and 55.6 percent below the average "
            "recorded over the last decade. Environmental researchers have attributed "
            "the decline to a combination of stronger enforcement against illegal "
            "logging operations, expanded satellite monitoring coverage, and increased "
            "cooperation between federal and state environmental agencies in the "
            "Amazon region."
        ),
    },

    # ── FAKE #1 ──────────────────────────────────────────────────────
    {
        "row_id": "manual_fake_01",
        "true_label": 0,  # fake
        "category": "fake",
        "source_note": "CNN Politics fact check, 'Trump's false claims at his NATO press conference' (Jul 8 2026) — the $19.2 trillion figure is explicitly debunked",
        "text": (
            "During a press conference this week, the president claimed that the "
            "United States now has $19.2 trillion invested domestically in just one "
            "year of his current administration, citing it as evidence of an "
            "unprecedented manufacturing boom. He stated that the country has the "
            "largest number of plants being built for the most money in American "
            "history, spanning car plants, AI plants, pharmaceutical plants, and "
            "other manufacturing facilities across the country. The claim was made "
            "as part of a broader argument that domestic investment has surged to "
            "historic highs under the current administration's economic policies, "
            "with the president describing it as the greatest one-year investment "
            "total the country has ever recorded."
        ),
    },

    # ── FAKE #2 ──────────────────────────────────────────────────────
    {
        "row_id": "manual_fake_02",
        "true_label": 0,  # fake
        "category": "fake",
        "source_note": "PolitiFact, 'False claim UK approved plan to spray COVID-19 vaccines from airplanes' — long-debunked viral claim",
        "text": (
            "A viral social media post claims that the United Kingdom government has "
            "officially approved a plan to spray COVID-19 vaccines over populated "
            "areas from airplanes, describing it as a new mass-vaccination strategy "
            "intended to reach residents who have not yet received a vaccine dose. "
            "The post alleges that the aerial spraying program has already received "
            "regulatory approval and is being prepared for rollout in major cities "
            "across the country, with the vaccine formulated to be absorbed through "
            "inhalation rather than injection. Supporters of the claim argue that "
            "this represents a covert effort to vaccinate the population without "
            "individual consent, and the post has been shared widely across multiple "
            "social media platforms since it first appeared."
        ),
    },

    # ── ABSTAIN-LEANING #1 ───────────────────────────────────────────
    {
        "row_id": "manual_abstain_01",
        "true_label": 1,  # real, but genuinely obscure/local
        "category": "abstain",
        "source_note": "SunnySkyz, 'Family Finds Rare Megalodon Tooth Hidden Inside a Rock on New Jersey Beach' (Aug 15 2026) — real but too niche/local for fact-check indexing",
        "text": (
            "A family beach outing turned into an unforgettable trip through "
            "prehistoric history when a Pennsylvania family discovered a large, "
            "intact megalodon tooth hidden inside a rock on a New Jersey beach. The "
            "family had been walking along the shoreline collecting ordinary shells "
            "and stones when one of the children noticed an unusually shaped rock "
            "with a dark, serrated edge protruding from its surface. On closer "
            "inspection, the object turned out to be a fossilized tooth from a "
            "megalodon, an extinct species of giant shark that lived millions of "
            "years ago and could grow to more than 50 feet in length. Fossil "
            "collectors say megalodon teeth occasionally wash up on beaches along "
            "the Atlantic coast, though finding one still embedded in a rock is "
            "considered unusual. The family has since had the tooth examined by a "
            "local fossil expert, who confirmed its authenticity."
        ),
    },

    # ── ABSTAIN-LEANING #2 ───────────────────────────────────────────
    {
        "row_id": "manual_abstain_02",
        "true_label": 1,  # real, but genuinely obscure/local
        "category": "abstain",
        "source_note": "SunnySkyz, 'Man Cuts Grass After Seeing Students Waiting at Bus Stop in Dangerous Conditions' (Aug 14 2026) — real but too niche/local for fact-check indexing",
        "text": (
            "Sometimes seeing a problem is all it takes to inspire someone to become "
            "part of the solution. That is exactly what happened when a local "
            "resident named Mark Waters noticed women and young children walking "
            "alongside a busy road and waiting for a school bus in grass that was "
            "taller than some of the children themselves. Concerned about the safety "
            "risk posed by the overgrown vegetation and the proximity of fast-moving "
            "traffic, Waters decided to take matters into his own hands. He retrieved "
            "his own lawn mower and spent the morning cutting back the grass along "
            "the roadside near the bus stop, clearing a safer waiting area for the "
            "children in his neighbourhood. Neighbours who witnessed the act of "
            "kindness shared photos and thanked Waters online, saying his initiative "
            "made the daily school commute noticeably safer for local families."
        ),
    },
]


def run_all(output_path: str):
    results = []
    for ex in EXAMPLES:
        print(f"\n{'='*70}")
        print(f"Running: {ex['row_id']}  ({ex['category']}, true_label={ex['true_label']})")
        print(f"Source: {ex['source_note']}")
        print(f"{'='*70}")

        result = run(ex["text"], verbose=True)

        result["row_id"] = ex["row_id"]
        result["true_label"] = ex["true_label"]
        result["category"] = ex["category"]
        result["source_note"] = ex["source_note"]
        result["text"] = ex["text"]
        results.append(result)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n\nSaved {len(results)} results to {output_path}")

    print(f"\n{'='*70}")
    print("  SUMMARY")
    print(f"{'='*70}")
    for r in results:
        trust = r.get("trust_pct")
        cov = r.get("coverage_rate")
        trust_str = f"{trust:.1f}%" if trust is not None else "None (no topics)"
        cov_str = f"{cov*100:.0f}%" if cov is not None else "None"
        print(f"  {r['row_id']:<20} category={r['category']:<8} "
              f"true_label={r['true_label']}  trust_pct={trust_str:<18} coverage={cov_str}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="six_examples_results.json",
                         help="Where to save the full structured results (default: six_examples_results.json)")
    args = parser.parse_args()
    run_all(args.output)
