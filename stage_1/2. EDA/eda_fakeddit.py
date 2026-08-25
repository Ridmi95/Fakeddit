from __future__ import annotations


# ── Standard library ──────────────────────────────────────────────────────────
import re
import sys
import warnings
from pathlib import Path

# ── Third-party ───────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

warnings.filterwarnings("ignore")

# ── Project config ────────────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).parent.parent / "config"))
import config as C

# ── Stage directories ─────────────────────────────────────────────────────────
STAGE_DIR = C.STAGE_DIRS["eda"]
OUT_DIR   = STAGE_DIR / "eda_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  VISUAL CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

# Both capitalised and lowercase keys — satisfies seaborn palette lookup.
PALETTE: dict[str, str] = {
    "fake": "#264653", "Fake": "#264653",
    "real": "#E9A825", "Real": "#E9A825",
}
COLORS: list[str] = ["#264653", "#E9A825"]
ACCENT_COLORS: list[str] = ["#2A9D8F", "#8D5B4C", "#6A8EAE", "#E76F51"]
# Sequential navy → amber (for gradients like subreddit ratio bars)
_navy_amber_cmap = mcolors.LinearSegmentedColormap.from_list(
    "navy_amber", ["#264653", "#E9C46A", "#E9A825"]
)
# Diverging navy → white → amber, centered at 0 (for correlation heatmaps)
_navy_amber_diverging = mcolors.LinearSegmentedColormap.from_list(
    "navy_amber_diverging", ["#264653", "#F5F5F0", "#E9A825"]
)

LABEL_MAP:    dict[int, str] = {0: "Fake", 1: "Real"}
THREE_LABELS: dict[int, str] = {
    0: "Fake\n(0)", 1: "Fake-True\nText (1)", 2: "Real\n(2)"
}
SIX_LABELS: dict[int, str] = {
    0: "Fake\nFake Img", 1: "Fake\nReal Img", 2: "Fake\nNo Img",
    3: "Real\nFake Img", 4: "Real\nNo Img",   5: "Real\nReal Img",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        150,
})

_COUNT_FMT = mticker.FuncFormatter(lambda x, _: f"{int(x):,}")

#fig: plt.Figure means the function expects a Matplotlib Figure object.
def _save(fig: plt.Figure, filename: str) -> None: #-> None means the function does not return anything.
    """Apply tight layout, save the figure, and close it."""
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename)
    plt.close(fig)
    print(f"  Saved: {filename}")


# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_prepare(tsv_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    # ── df_clean: reuse the already-cleaned pipeline output ────────────────
    print(f"Loading cleaned data: {C.FAKEDDIT_CLEAN}")
    if not C.FAKEDDIT_CLEAN.exists():
        raise FileNotFoundError(
            f"{C.FAKEDDIT_CLEAN} not found — run clean_fakeddit.py first."
        )
    df_clean = pd.read_parquet(C.FAKEDDIT_CLEAN)
    df_clean["label_name"] = df_clean["label"].map(LABEL_MAP)
    df_clean["text_len"]   = df_clean["text"].str.len()
    df_clean["word_count"] = df_clean["text"].str.split().str.len()
    print(f"  Clean rows: {len(df_clean):,}  |  Columns: {len(df_clean.columns)}")
    print(f"  Fake: {(df_clean['label']==0).sum():,}  |  Real: {(df_clean['label']==1).sum():,}\n")

    # ── df_raw: only for plots that need pre-cleaning state ────────────────
    print(f"Loading raw data (for pre-cleaning plots only): {tsv_path}")
    df_raw = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    print(f"  Raw rows: {len(df_raw):,}  |  Columns: {len(df_raw.columns)}")

    df_raw["label"] = (df_raw["3_way_label"].astype(int) == 2).astype(int)
    df_raw["text_len"] = df_raw["title"].fillna("").str.len()
    n_would_drop = int((df_raw["text_len"] < C.MIN_TEXT_LEN).sum())
    print(f"  Rows below MIN_TEXT_LEN={C.MIN_TEXT_LEN}: {n_would_drop:,} "
          f"({n_would_drop/len(df_raw)*100:.2f}%)\n")

    return df_raw, df_clean


def print_dataset_preview(df: pd.DataFrame, n: int = 10) -> None:
    """Print the first n rows showing key columns."""
    cols = ["id", "title", "clean_title", "3_way_label", "6_way_label", "label", "label_name"]
    cols = [c for c in cols if c in df.columns]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", 50)
    pd.set_option("display.width", 200)
    print("=" * 80)
    print(f"FIRST {n} ROWS OF DATASET")
    print("=" * 80)
    print(df[cols].head(n).to_string(index=True))
    print("=" * 80 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
#  PLOT FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_class_distribution(df: pd.DataFrame) -> None:
    """Plot 1 — Binary class bar chart."""
    print("Plot 1: Class distribution …")
    counts = df["label_name"].value_counts().reindex(["Fake", "Real"])
    fig, ax = plt.subplots(figsize=(6, 4))
    bars    = ax.bar(counts.index, counts.values, color=COLORS, width=0.5, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 300,
            f"{val:,}\n({val / len(df) * 100:.1f}%)",
            ha="center", va="bottom", fontsize=10,
        )
    ax.set_title("Class Distribution (Binary Label)")
    ax.set_ylabel("Number of Articles")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.yaxis.set_major_formatter(_COUNT_FMT)
    _save(fig, "01_class_distribution.png")


def plot_label_granularity(df_raw: pd.DataFrame) -> None:
    """Plot 2 — 3-way label distribution."""
    print("Plot 2: Label granularity (3-way) …")
    fig, ax = plt.subplots(figsize=(7, 4.5))

    three = df_raw["3_way_label"].value_counts().sort_index()
    ax.bar(
        [THREE_LABELS[i] for i in three.index],
        three.values,
        color=[ACCENT_COLORS[0], ACCENT_COLORS[1], ACCENT_COLORS[2]], edgecolor="white",
    )
    for idx, val in enumerate(three.values):
        ax.text(idx, val + 200, f"{val:,}", ha="center", fontsize=9)
    ax.set_title("3-Way Label Distribution")
    ax.set_ylabel("Count")
    ax.yaxis.set_major_formatter(_COUNT_FMT)

    fig.suptitle("Fakeddit Label Granularity", fontweight="bold", fontsize=14)
    _save(fig, "02_label_distributions.png")


def plot_numerical_distributions(df: pd.DataFrame) -> None:
    """Plot 3 — Histograms for text_len and word_count only."""
    print("Plot 3: Numerical feature distributions (text_len, word_count) …")
    candidate_cols = ["text_len", "word_count"]
    num_cols  = [c for c in candidate_cols if c in df.columns]
    fig, axes = plt.subplots(1, len(num_cols), figsize=(6 * len(num_cols), 4.5))
    if len(num_cols) == 1:
        axes = [axes]

    for i, col in enumerate(num_cols):
        data = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        lo, hi = data.quantile(0.01), data.quantile(0.99)
        axes[i].hist(data.clip(lo, hi), bins=40, color=ACCENT_COLORS[1],
                     alpha=0.85, edgecolor="none")
        axes[i].set_title(col)
        axes[i].set_ylabel("Count")
        axes[i].yaxis.set_major_formatter(_COUNT_FMT)

    fig.suptitle("Distribution of Text Length and Word Count", fontweight="bold", fontsize=14)
    _save(fig, "03_all_numerical_distributions.png")


def plot_missing_values(df_raw: pd.DataFrame) -> None:
    """Plot 4 — Missing values per column."""
    print("Plot 4: Missing values …")
    missing = df_raw.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, max(3, len(missing) * 0.4 + 1)))

    if missing.empty:
        ax.text(0.5, 0.5, "No missing values found ✓",
                ha="center", va="center", fontsize=13, transform=ax.transAxes)
    else:
        bars = ax.barh(missing.index, missing.values, color=ACCENT_COLORS[0], edgecolor="none")
        for bar, val in zip(bars, missing.values):
            ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height() / 2,
                    f"{val:,} ({val / len(df_raw) * 100:.1f}%)", va="center", fontsize=9)
        ax.set_xlabel("Missing Count")
        ax.invert_yaxis()
        print(f"  Missing:\n{missing.to_string()}")

    ax.set_title("Missing Values per Column")
    _save(fig, "04_missing_values.png")


def plot_text_anomalies(df_raw: pd.DataFrame) -> None:
    """Plot 5 — Text length categories highlighting anomalous rows (Ranawaka 2022, Fig.6–7)."""
    print("Plot 5: Text anomaly check …")
    max_len = max(500, int(df_raw["text_len"].max()))
    bins    = [0, 5, 20, 50, 100, 200, 500, max_len + 1]
    labels = ["Empty\n(<5)", "Very Short\n(5–20)", "Short\n(20–50)",
              "Medium\n(50–100)", "Normal\n(100–200)", "Long\n(200–500)", "Very Long\n(500+)"]
    counts     = (pd.cut(df_raw["text_len"], bins=bins, labels=labels, right=False)
                  .value_counts().reindex(labels).fillna(0))
    bar_colors = [ACCENT_COLORS[0]] + [COLORS[1]] * (len(labels) - 1)
    fig, ax    = plt.subplots(figsize=(10, 4))
    bars       = ax.bar(labels, counts.values, color=bar_colors, edgecolor="white")

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{int(val):,}", ha="center", fontsize=9)

    n_empty = int((df_raw["text_len"] < C.MIN_TEXT_LEN).sum())
    print(f"  Empty/too-short (will be dropped): {n_empty:,} ({n_empty/len(df_raw)*100:.2f}%)")
    ax.set_title("Text Length Categories — Anomaly Detection\n(red = dropped during cleaning)")
    ax.set_ylabel("Number of Articles")
    ax.yaxis.set_major_formatter(_COUNT_FMT)
    _save(fig, "05_text_anomaly_check.png")


def plot_duplicate_analysis(df: pd.DataFrame) -> None:
    """Plot 6 — Three categories of duplicate records."""
    print("Plot 6: Duplicate analysis …")
    exact_dups = int(df.duplicated(subset=["text", "label"]).sum())
    text_dups  = int(df.duplicated(subset=["text"]).sum())
    id_dups    = int(df.duplicated(subset=["id"]).sum()) if "id" in df.columns else 0

    categories = {
        "Exact\n(text+label)":   exact_dups,
        "Same text\ndiff label": text_dups - exact_dups,
        "Same ID":               id_dups,
    }
    for key, val in categories.items():
        print(f"  {key.replace(chr(10), ' ')}: {val:,}")

    fig, ax = plt.subplots(figsize=(6, 4))
    bars    = ax.bar(list(categories.keys()), list(categories.values()),
                     color=[COLORS[0], ACCENT_COLORS[0], ACCENT_COLORS[1]], edgecolor="white", width=0.5)
    for bar, val in zip(bars, categories.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                f"{val:,}", ha="center", fontsize=10)
    ax.set_title("Duplicate Records Analysis")
    ax.set_ylabel("Count")
    _save(fig, "06_duplicate_analysis.png")


def plot_text_length_by_label(df: pd.DataFrame) -> None:
    """Plot 7 — Overlapping histograms of character and word length by label."""
    print("Plot 7: Text length by label …")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    specs     = [
        ("text_len",   300, 50, "Characters (clipped at 300)"),
        ("word_count",  60, 40, "Words (clipped at 60)"),
    ]
    for ax, (col, clip_val, bins, xlabel) in zip(axes, specs):
        for label_val, label_name, color in [(0, "Fake", COLORS[0]), (1, "Real", COLORS[1])]:
            subset = df.loc[df["label"] == label_val, col]
            ax.hist(subset.clip(0, clip_val), bins=bins, alpha=0.6,
                    color=color, label=label_name, edgecolor="none")
            ax.axvline(subset.median(), color=color, linestyle="--", linewidth=1.5, alpha=0.9)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.legend()

    axes[0].set_title("Character Length Distribution")
    axes[1].set_title("Word Count Distribution")
    fig.suptitle("Text Length by Label  (dashed = median)", fontweight="bold", fontsize=14)

    print("  Text statistics:")
    for label_val, label_name in [(0, "Fake"), (1, "Real")]:
        sub = df[df["label"] == label_val]
        print(f"    {label_name} — char mean/median: "
              f"{sub['text_len'].mean():.1f} / {sub['text_len'].median():.1f}  |  "
              f"word mean/median: {sub['word_count'].mean():.1f} / {sub['word_count'].median():.1f}")
    _save(fig, "07_text_length_by_label.png")


def plot_wordcount_boxplot(df: pd.DataFrame, clip_at: int = 60) -> None:
    """Plot 8 — Box plot of word count per label class."""
    print("Plot 8: Word count boxplot …")
    plot_df = df[df["word_count"] <= clip_at].copy()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=plot_df, x="label_name", y="word_count",
                palette=PALETTE, order=["Fake", "Real"],
                width=0.4, linewidth=1.2, ax=ax, fliersize=2)
    for idx, name in enumerate(["Fake", "Real"]):
        med = plot_df.loc[plot_df["label_name"] == name, "word_count"].median()
        ax.text(idx, med + 0.5, f"median={med:.0f}",
                ha="center", fontsize=9, color="white", fontweight="bold")
    ax.set_title("Word Count by Label")
    ax.set_xlabel("")
    ax.set_ylabel("Word Count")
    _save(fig, "08_wordcount_boxplot.png")


def plot_top_subreddits(df: pd.DataFrame, n: int = 15) -> None:
    """Plot 9 — Top subreddits coloured by real/fake ratio (Ranawaka 2022, Fig.9)."""
    print("Plot 9: Top subreddits …")
    if "subreddit" not in df.columns:
        print("  Skipped: 'subreddit' column not found.")
        return
    top_n     = df["subreddit"].value_counts().head(n).index
    counts_sr = df["subreddit"].value_counts().reindex(top_n)
    ratio     = df[df["subreddit"].isin(top_n)].groupby("subreddit")["label"].mean().reindex(top_n)

    fig, ax   = plt.subplots(figsize=(10, 6))
    bars      = ax.barh(range(len(top_n)), counts_sr.values,
                        color=[_navy_amber_cmap(r) for r in ratio.values], edgecolor="none")
    ax.set_yticks(range(len(top_n)))
    ax.set_yticklabels(top_n, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Posts")
    ax.set_title(f"Top {n} Subreddits\n(green = mostly real, red = mostly fake)")
    ax.xaxis.set_major_formatter(_COUNT_FMT)
    for bar, val in zip(bars, counts_sr.values):
        ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=8)
    _save(fig, "09_top_subreddits.png")


def plot_subreddit_label_ratio(df: pd.DataFrame, n: int = 10) -> None:
    """Plot 10 — Stacked bar showing fake/real proportion per subreddit."""
    print("Plot 10: Subreddit label ratio …")
    if "subreddit" not in df.columns:
        print("  Skipped: 'subreddit' column not found.")
        return
    top_n   = df["subreddit"].value_counts().head(n).index
    order   = df[df["subreddit"].isin(top_n)]["subreddit"].value_counts().index
    grp     = (df[df["subreddit"].isin(top_n)]
               .groupby(["subreddit", "label_name"])
               .size()
               .unstack(fill_value=0)
               .reindex(order))
    grp_pct = grp.div(grp.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(10, 5))
    grp_pct[["Fake", "Real"]].plot(kind="barh", stacked=True, color=COLORS,
                                    ax=ax, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Percentage (%)")
    ax.set_title(f"Fake vs Real Ratio — Top {n} Subreddits")
    ax.legend(["Fake", "Real"], loc="lower right")
    ax.invert_yaxis()
    _save(fig, "10_subreddit_label_ratio.png")


def plot_tfidf_words(df: pd.DataFrame, top_n: int = 20) -> None:
    """Plot 12 — Top TF-IDF terms for fake and real articles."""
    print("Plot 12: TF-IDF distinctive words …")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, label_val, label_name, color in [
        (axes[0], 0, "Fake", COLORS[0]),
        (axes[1], 1, "Real", COLORS[1]),
    ]:
        subset = df.loc[df["label"] == label_val, "text"].dropna()
        tfidf  = TfidfVectorizer(max_features=3000, stop_words="english",
                                  ngram_range=(1, 2), min_df=5)
        tfidf.fit(subset)
        scored      = sorted(zip(tfidf.get_feature_names_out(), tfidf.idf_), key=lambda x: -x[1])
        words, vals = zip(*scored[:top_n])
        ax.barh(range(top_n), vals, color=color, alpha=0.85, edgecolor="none")
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(words, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"Top Distinctive Words — {label_name}")
        ax.set_xlabel("TF-IDF Score")

    fig.suptitle("Most Distinctive Words by Label (TF-IDF)", fontweight="bold", fontsize=14)
    _save(fig, "12_tfidf_words.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """Plot 13 — Lower-triangle correlation heatmap (Ranawaka 2022, Fig.16)."""
    print("Plot 13: Correlation heatmap …")
    candidate = ["label", "3_way_label", "6_way_label", "word_count",
                  "text_len", "score", "num_comments", "upvote_ratio", "hasImage"]
    cols = [c for c in candidate if c in df.columns]
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt="+.2f", cmap=_navy_amber_diverging,
        vmin=-1, vmax=1, center=0, square=True, linewidths=1, linecolor="white",
        annot_kws={"size": 11, "weight": "bold"}, ax=ax,
        cbar_kws={"shrink": 0.8, "label": "Correlation coefficient"},
    )
    ax.set_title("Correlation Heatmap — Numeric Features vs Label", fontsize=14, pad=14)
    ax.tick_params(axis="both", labelsize=10)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    _save(fig, "13_correlation_heatmap.png")


def plot_title_style_by_label(df: pd.DataFrame) -> None:
    """Plot 15 — Clickbait-style title signals by label: ALL-CAPS ratio,
    exclamation marks, question marks. These are classic distinguishing
    signals in fake-news literature (sensational punctuation/casing).
    """
    print("Plot 15: Title style signals (caps/punctuation) by label …")
    if "title" not in df.columns:
        print("  Skipped: 'title' column not found.")
        return

    titles = df["title"].fillna("")

    def _caps_ratio(s: str) -> float:
        letters = [c for c in s if c.isalpha()]
        if not letters:
            return 0.0
        return sum(1 for c in letters if c.isupper()) / len(letters)

    style = pd.DataFrame({
        "label_name":   df["label_name"],
        "caps_ratio":   titles.map(_caps_ratio) * 100,
        "exclamations": titles.str.count("!"),
        "questions":    titles.str.count(r"\?"),
    })

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    specs = [
        ("caps_ratio",   "ALL-CAPS Letters (%)",   axes[0]),
        ("exclamations", "Exclamation Marks (!)",  axes[1]),
        ("questions",    "Question Marks (?)",     axes[2]),
    ]
    for col, title_text, ax in specs:
        means = style.groupby("label_name")[col].mean().reindex(["Fake", "Real"])
        bars  = ax.bar(means.index, means.values, color=COLORS, width=0.5, edgecolor="white")
        for bar, val in zip(bars, means.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{val:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title_text)
        ax.set_ylabel("Average per title")

    fig.suptitle("Title Style Signals by Label (avg. per title)", fontweight="bold", fontsize=14)
    print("  Averages:\n" + style.groupby("label_name")[["caps_ratio", "exclamations", "questions"]]
          .mean().round(3).to_string())
    _save(fig, "15_title_style_by_label.png")


def plot_length_category_by_label(df: pd.DataFrame) -> None:
    """Plot 16 — Stacked percentage bar: within each text-length bucket,
    what proportion is fake vs real. Complements plot_text_anomalies
    (which shows raw counts per bucket, not broken down by label) by
    directly showing whether short/long text skews toward one class.
    """
    print("Plot 16: Length category by label …")
    bins   = [0, 20, 50, 100, 200, df["text_len"].max() + 1]
    labels = ["Very Short\n(<20)", "Short\n(20–50)", "Medium\n(50–100)",
              "Normal\n(100–200)", "Long\n(200+)"]
    df_binned = df.copy()
    df_binned["length_bin"] = pd.cut(df_binned["text_len"], bins=bins, labels=labels, right=False)

    grp     = (df_binned.groupby(["length_bin", "label_name"], observed=True)
               .size().unstack(fill_value=0).reindex(labels))
    grp_pct = grp.div(grp.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(9, 4.5))
    grp_pct[["Fake", "Real"]].plot(kind="bar", stacked=True, color=COLORS,
                                    ax=ax, edgecolor="white", linewidth=0.5, rot=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f%%", label_type="center", fontsize=9, color="white")
    ax.set_title("Fake vs Real Proportion — by Text Length Category")
    ax.set_xlabel("")
    ax.set_ylabel("Percentage (%)")
    ax.legend(loc="upper right")
    _save(fig, "16_length_category_by_label.png")


def plot_title_clean_divergence(df: pd.DataFrame) -> None:
    """Plot 17 — How often does 'title' diverge substantially from
    'clean_title', and does that divergence rate differ by label? A high
    divergence rate for one class could indicate more editorializing /
    embellishment in the raw title relative to the "clean" version.
    """
    print("Plot 17: Title vs clean_title divergence by label …")
    if "clean_title" not in df.columns:
        print("  Skipped: 'clean_title' column not found.")
        return

    def _norm(s: object) -> str:
        if not isinstance(s, str):
            return ""
        return re.sub(r"[^\w\s]", "", s).lower().strip()

    t_norm = df["title"].map(_norm)
    c_norm = df["clean_title"].map(_norm)
    same   = t_norm == c_norm

    div_df = pd.DataFrame({"label_name": df["label_name"], "same": same})
    rate   = (1 - div_df.groupby("label_name")["same"].mean()) * 100
    rate   = rate.reindex(["Fake", "Real"])

    fig, ax = plt.subplots(figsize=(6, 4))
    bars    = ax.bar(rate.index, rate.values, color=COLORS, width=0.5, edgecolor="white")
    for bar, val in zip(bars, rate.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_title("Title / Clean-Title Divergence Rate by Label")
    ax.set_ylabel("% of rows where title ≠ clean_title")
    ax.set_ylim(0, max(rate.values) * 1.25)
    print(f"  Divergence rate — Fake: {rate.get('Fake', 0):.1f}%  |  Real: {rate.get('Real', 0):.1f}%")
    _save(fig, "17_title_clean_divergence.png")


def plot_title_starting_words(df: pd.DataFrame, top_n: int = 10) -> None:
    """Plot 18 — Most common FIRST WORD of the title, by label. Certain
    openers ("BREAKING", "WATCH", numerals) are classic framing devices —
    seeing whether they cluster into one class is directly relevant to
    understanding what your topic extractor will see at the "headline"
    position (which your position-weighting scheme weighs 2.0x).
    """
    print("Plot 18: Title starting words by label …")
    if "title" not in df.columns:
        print("  Skipped: 'title' column not found.")
        return

    def _first_word(s: object) -> str:
        if not isinstance(s, str) or not s.strip():
            return ""
        return s.strip().split()[0].strip(".,!?:;\"'").upper()

    first_words = df["title"].map(_first_word)
    tmp = pd.DataFrame({"label_name": df["label_name"], "first_word": first_words})
    tmp = tmp[tmp["first_word"] != ""]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, name, color in [(axes[0], "Fake", COLORS[0]), (axes[1], "Real", COLORS[1])]:
        top = tmp.loc[tmp["label_name"] == name, "first_word"].value_counts().head(top_n)
        ax.barh(top.index[::-1], top.values[::-1], color=color, edgecolor="none")
        ax.set_title(f"Top {top_n} First Words — {name}")
        ax.set_xlabel("Count")

    fig.suptitle("Most Common Title Starting Words by Label", fontweight="bold", fontsize=14)
    _save(fig, "18_title_starting_words.png")


def plot_number_presence_by_label(df: pd.DataFrame) -> None:
    """Plot 19 — Percentage of titles containing a digit, by label.
    Numerals ("5 reasons why...", "in 2024...") are a classic clickbait /
    listicle framing signal worth checking against your label classes.
    """
    print("Plot 19: Digit presence in title by label …")
    if "title" not in df.columns:
        print("  Skipped: 'title' column not found.")
        return

    has_digit = df["title"].fillna("").str.contains(r"\d", regex=True)
    tmp  = pd.DataFrame({"label_name": df["label_name"], "has_digit": has_digit})
    pct  = (tmp.groupby("label_name")["has_digit"].mean() * 100).reindex(["Fake", "Real"])

    fig, ax = plt.subplots(figsize=(6, 4))
    bars    = ax.bar(pct.index, pct.values, color=COLORS, width=0.5, edgecolor="white")
    for bar, val in zip(bars, pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_title("Titles Containing a Number, by Label")
    ax.set_ylabel("% of titles with ≥1 digit")
    ax.set_ylim(0, max(pct.values) * 1.25)
    print(f"  Contains digit — Fake: {pct.get('Fake', 0):.1f}%  |  Real: {pct.get('Real', 0):.1f}%")
    _save(fig, "19_number_presence_by_label.png")


def plot_avg_word_length_by_label(df: pd.DataFrame) -> None:
    """Plot 20 — Average word length (characters per word) by label, a
    rough proxy for vocabulary complexity / formality of the writing.
    """
    print("Plot 20: Average word length by label …")

    def _avg_word_len(s: object) -> float:
        if not isinstance(s, str) or not s.strip():
            return 0.0
        words = s.split()
        return sum(len(w) for w in words) / len(words)

    tmp = pd.DataFrame({
        "label_name": df["label_name"],
        "avg_word_len": df["text"].map(_avg_word_len),
    })

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.violinplot(data=tmp, x="label_name", y="avg_word_len",
                   palette=PALETTE, order=["Fake", "Real"],
                   inner="quartile", ax=ax, linewidth=1)
    ax.set_title("Average Word Length by Label\n(proxy for vocabulary complexity)")
    ax.set_xlabel("")
    ax.set_ylabel("Avg. characters per word")
    means = tmp.groupby("label_name")["avg_word_len"].mean()
    print(f"  Avg word length — Fake: {means.get('Fake', 0):.2f}  |  Real: {means.get('Real', 0):.2f}")
    _save(fig, "20_avg_word_length_by_label.png")


# ─────────────────────────────────────────────────────────────────────────────
#  SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame) -> None:
    """Print a formatted summary statistics table."""
    n_dropped   = len(df_raw) - len(df_clean)
    n_exact_dup = int(df_clean.duplicated(subset=["text", "label"]).sum())

    def _stats(series: pd.Series) -> str:
        return f"mean={series.mean():.1f}  median={series.median():.1f}"

    print("\n" + "=" * 65)
    print("DATASET SUMMARY STATISTICS")
    print("=" * 65)
    print(f"Total raw rows           : {len(df_raw):,}")
    print(f"After dropping empties   : {len(df_clean):,}  "
          f"(dropped {n_dropped:,}, {n_dropped/len(df_raw)*100:.1f}%)")
    print(f"Exact duplicates found   : {n_exact_dup:,}")
    print()
    print("Class distribution (cleaned):")
    for label_val, label_name in [(0, "Fake"), (1, "Real")]:
        n = (df_clean["label"] == label_val).sum()
        print(f"  {label_name} (label={label_val}): {n:,}  ({n/len(df_clean)*100:.1f}%)")
    print()
    print("Text character length:")
    print(f"  Overall  — {_stats(df_clean['text_len'])}  max={df_clean['text_len'].max()}")
    for label_val, label_name in [(0, "Fake"), (1, "Real")]:
        print(f"  {label_name}     — {_stats(df_clean.loc[df_clean['label']==label_val, 'text_len'])}")
    print()
    print("Word count:")
    for label_val, label_name in [(0, "Fake"), (1, "Real")]:
        print(f"  {label_name}     — {_stats(df_clean.loc[df_clean['label']==label_val, 'word_count'])}")
    if "score" in df_clean.columns:
        print()
        print("Upvote score:")
        for label_val, label_name in [(0, "Fake"), (1, "Real")]:
            print(f"  {label_name}     — {_stats(df_clean.loc[df_clean['label']==label_val, 'score'])}")
    print()
    print(f"All plots saved to: {OUT_DIR.resolve()}")
    print("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    df_raw, df_clean = load_and_prepare(C.FAKEDDIT_TSV)
    print_dataset_preview(df_clean)

    plot_class_distribution(df_clean)
    plot_label_granularity(df_raw)
    plot_numerical_distributions(df_clean)
    plot_missing_values(df_raw)
    plot_text_anomalies(df_raw)
    plot_duplicate_analysis(df_clean)
    plot_text_length_by_label(df_clean)
    plot_wordcount_boxplot(df_clean)
    plot_top_subreddits(df_clean)
    plot_subreddit_label_ratio(df_clean)
    plot_tfidf_words(df_clean)
    plot_correlation_heatmap(df_clean)
    plot_title_style_by_label(df_clean)
    plot_length_category_by_label(df_clean)
    plot_title_clean_divergence(df_clean)
    plot_title_starting_words(df_clean)
    plot_number_presence_by_label(df_clean)
    plot_avg_word_length_by_label(df_clean)

    print_summary(df_raw, df_clean)


if __name__ == "__main__":
    main()
