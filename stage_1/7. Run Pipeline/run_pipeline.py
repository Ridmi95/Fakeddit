import argparse
import json
import sys
from pathlib import Path

from sklearn.model_selection import train_test_split

STAGE_1_ROOT = Path(__file__).parent.parent   # stage_1/

sys.path.insert(0, str(STAGE_1_ROOT / "config"))
sys.path.insert(0, str(STAGE_1_ROOT / "3. Topic Extraction"))
sys.path.insert(0, str(STAGE_1_ROOT / "4. Position Ranking"))
sys.path.insert(0, str(STAGE_1_ROOT / "5. Agent Verifier"))
sys.path.insert(0, str(STAGE_1_ROOT / "6. Trust Score"))

import config as C
from topic_extraction import TopicExtractor      # Stage 1
from position_ranking import rank_topics         # Stage 2
from agent_verifier import AgentVerifier         # Stage 3
from trust_score import compute_trust_score      # Stage 4

_extractor = TopicExtractor()
_verifier  = AgentVerifier()


def _resolve_output_path(output: str) -> Path:
    given = Path(output)
    if "/" in output or "\\" in output:
        resolved = given
    else:
        resolved = C.RESULTS_DIR / given

    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def run(
    text: str,
    verbose: bool = True,
    unverified_handling: str = C.UNVERIFIED_HANDLING,
    aggregation_mode: str = C.AGGREGATION_MODE,
) -> dict:

    candidates = _extractor.extract(text)

    topics = rank_topics(text, candidates)

    topics = _verifier.verify_topics(topics)
    result = compute_trust_score(
        topics,
        unverified_handling=unverified_handling,
        aggregation_mode=aggregation_mode,
    )

    if verbose:
        if result["trust_pct"] is None:
            print(f"\n{'='*60}")
            print("  No topics extracted for this article — nothing to")
            print("  verify. (Likely very short input text.)")
            print(f"{'='*60}")
        else:
            trust = result["trust_pct"]
            print(f"\n{'='*60}")
            print(f"  Trust score: {trust:.1f}%  "
                  f"({'HIGH' if trust > 70 else 'MEDIUM' if trust > 40 else 'LOW'})")
            print(f"  Topic coverage: {result['coverage_rate']*100:.0f}%")
            print(f"{'='*60}")

        print("\nTopic breakdown:")
        for t in result["topic_breakdown"]:
            vs  = t["verify_score"]
            bar = "█" * int((vs or 0.5) * 10) + "░" * (10 - int((vs or 0.5) * 10))
            print(
                f"  {t['rank']}. [{t['position']:<14}] {t['phrase']:<35} "
                f"  score={vs if vs is not None else '?':>5}  {bar}  "
                f"evidence={t['evidence_count']}"
            )
        print()

    return result


def run_batch(
    n: int,
    output: str,
    split: str = "all",
    unverified_handling: str = C.UNVERIFIED_HANDLING,
    aggregation_mode: str = C.AGGREGATION_MODE,
) -> None:

    import pandas as pd

    output_path = _resolve_output_path(output)
    checkpoint_path = output_path.with_name(output_path.stem + "_checkpoint.json")

    df = pd.read_parquet(C.FAKEDDIT_CLEAN)

    if split != "all":
        if "split" not in df.columns:
            raise ValueError(
                f"--split {split!r} requested but no 'split' column found in "
                f"{C.FAKEDDIT_CLEAN}. Re-run clean_fakeddit.py, or pass --split all."
            )
        df = df[df["split"] == split].copy()
        if df.empty:
            raise ValueError(f"No rows found for split={split!r}.")

    n = min(n, len(df))

    if n >= len(df):
        sample = df.copy()
    else:
        sample, _ = train_test_split(
            df, train_size=n, stratify=df["label"], random_state=C.RANDOM_SEED,
        )
    all_results: list = []
    done_ids: set = set()
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path) as f:
                all_results = json.load(f)
            done_ids = {r["row_id"] for r in all_results}
            print(
                f"Resuming from checkpoint: {len(done_ids)} rows already "
                f"done ({checkpoint_path})"
            )
        except (json.JSONDecodeError, OSError, KeyError):
            print(
                f"WARNING: {checkpoint_path} exists but couldn't be read — "
                f"starting fresh instead of resuming."
            )
            all_results = []
            done_ids = set()

    print(
        f"Running pipeline on {len(sample)} sampled rows "
        f"(split={split}) from {C.FAKEDDIT_CLEAN} ..."
    )
    if done_ids:
        print(f"  {len(done_ids)} already done, {len(sample) - len(done_ids)} remaining")

    n_empty_topics = sum(1 for r in all_results if len(r.get("topic_breakdown", [])) == 0)
    CHECKPOINT_EVERY = 25

    for i, row in enumerate(sample.itertuples(), 1):
        if row.id in done_ids:
            continue

        result = run(
            row.text, verbose=False,
            unverified_handling=unverified_handling,
            aggregation_mode=aggregation_mode,
        )   # "text" — the built field from clean_fakeddit.py Step 4
        result["row_id"]     = row.id
        result["true_label"] = row.label
        result["split"]      = getattr(row, "split", None)
        all_results.append(result)

        if len(result["topic_breakdown"]) == 0:
            n_empty_topics += 1

        if i % CHECKPOINT_EVERY == 0:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint_path, "w") as f:
                json.dump(all_results, f, indent=2)
            _verifier.save_cache()

        if i % 50 == 0:
            print(f"  ...{i}/{len(sample)} done")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    _verifier.save_cache()
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    print(f"\nSaved {len(all_results)} results to {output_path}")
    if n_empty_topics:
        print(
            f"Note: {n_empty_topics}/{len(all_results)} rows produced zero "
            f"topics (likely very short text) — worth a quick look."
        )


def main():
    parser = argparse.ArgumentParser(description="Run the fake news verification pipeline")
    parser.add_argument("--text", type=str, default=None,
                        help="Article text to verify")
    parser.add_argument("--json", action="store_true",
                        help="Output raw JSON result")
    parser.add_argument("--dataset", action="store_true",
                        help="Run in batch mode using fakeddit_clean.parquet instead of --text")
    parser.add_argument("--n", type=int, default=500,
                        help="Number of rows to sample in --dataset mode (default: 500)")
    parser.add_argument("--split", type=str, default="all",
                        choices=["all", "train", "val", "test"],
                        help="Restrict --dataset sampling to one split (default: all)")
    parser.add_argument("--output", type=str, default="pipeline_results.json",
                        help="Filename (resolved inside config.RESULTS_DIR) or full path "
                             "for --dataset batch results (JSON)")
    parser.add_argument("--unverified-handling", choices=["abstain", "exclude"],
                        default=C.UNVERIFIED_HANDLING,
                        help="Ablation: checkable topics with no verification response "
                             "stay in trust_pct at ABSTAIN_SCORE (default), or are "
                             "excluded from it entirely")
    parser.add_argument("--aggregation-mode", choices=["weighted_mean", "mean_min_coverage"],
                        default=C.AGGREGATION_MODE,
                        help="Ablation: plain importance-weighted mean (default), or a "
                             "blend of weighted mean, worst adjusted score, and verified "
                             "coverage")
    parser.add_argument("--use-agent", action="store_true",
                        help="Use the optional LangChain agent for Stage 3 verification "
                             "instead of the default deterministic path. Uses a LOCAL "
                             "model via Ollama (no API key, no external cost) — requires "
                             "`pip install langchain langchain-ollama`, Ollama installed "
                             "(ollama.com) and running, and the model pulled once via "
                             "`ollama pull llama3.2:3b`. See agent_verifier.py's "
                             "AgentVerifier class docstring for the full tradeoffs. "
                             "Off by default.")
    args = parser.parse_args()

    if args.use_agent:
        global _verifier
        print("⚠️  --use-agent enabled: Stage 3 will use the LangChain agent "
              "(local Ollama model — make sure the Ollama app/service is "
              "running, or every topic will silently fall back to the "
              "deterministic path — see agent_verifier.py for details).")
        _verifier = AgentVerifier(use_agent=True)

    if args.dataset:
        run_batch(
            args.n, args.output, split=args.split,
            unverified_handling=args.unverified_handling,
            aggregation_mode=args.aggregation_mode,
        )
        return

    if args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.print_help()
        sys.exit(1)

    result = run(
        text, verbose=not args.json,
        unverified_handling=args.unverified_handling,
        aggregation_mode=args.aggregation_mode,
    )

    if args.json:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
