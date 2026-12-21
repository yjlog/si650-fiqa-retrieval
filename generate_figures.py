"""Render manuscript and slide figures using only verified run outputs and the corpus."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from src.common import OUT, ROOT, load, read_table
from src.dataset import read_data

NAVY = "#152d43"
BLUE = "#3866ab"
GREEN = "#007866"
LIGHT = "#a2b2c4"
MUTED = "#455e72"
GRID = "#dce5eb"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "text.color": NAVY,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)


def canvas(title, note, n=2):
    fig, axs = plt.subplots(1, n, figsize=(12, 6.25), squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.96, bottom=0.19, top=0.75, wspace=0.26)
    fig.text(0.05, 0.9, title, size=21, weight="bold")
    fig.text(0.05, 0.835, note, size=12, color=MUTED)
    return fig, axs[0]


def export(fig, name, foot):
    fig.text(0.05, 0.049, foot, size=10.3, color=MUTED)
    for ext in ["png", "pdf", "svg"]:
        dest = ROOT / "figures" / ext / f"{name}.{ext}"
        dest.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(dest, dpi=200, facecolor="white")
        if ext == "svg":
            lines = dest.read_text(encoding="utf8").splitlines()
            dest.write_text(
                "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf8"
            )
    plt.close(fig)


def style(ax, title):
    ax.set_title(title, loc="left", pad=12, size=14, weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.75)


def bars(ax, title, labels, vals, colors, fmt=".3f", top=None):
    style(ax, title)
    rects = ax.bar(range(len(vals)), vals, color=colors, width=0.6)
    ax.set_xticks(range(len(vals)), labels)
    ax.set_ylim(0, top or max(vals) * 1.28)
    ax.bar_label(
        rects, labels=[format(x, fmt) for x in vals], padding=5, size=12, weight="bold"
    )


def pipeline():
    f, (ax,) = canvas(
        "Three ways to rank the same financial passages",
        "All methods search the full FiQA collection. Relevance labels enter only at evaluation.",
        1,
    )
    f.subplots_adjust(left=0.035, right=0.965, bottom=0.13, top=0.785)
    ax.axis("off")

    def box(x, y, w, h, head, detail, color=NAVY):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.006,rounding_size=.018",
                fc=color,
                ec="none",
            )
        )
        ax.text(
            x + w / 2,
            y + h * 0.68,
            head,
            color="white",
            ha="center",
            va="center",
            weight="bold",
            size=13,
        )
        ax.text(
            x + w / 2,
            y + h * 0.32,
            detail,
            color="white",
            ha="center",
            va="center",
            size=11.2,
            linespacing=1.35,
        )

    def arrow(x, y, a, b):
        ax.annotate(
            "",
            xy=(a, b),
            xytext=(x, y),
            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5, mutation_scale=14),
        )

    box(
        0.015,
        0.31,
        0.205,
        0.38,
        "FiQA inputs",
        "57,638 passages\n500 dev questions\n648 test questions",
    )
    for y, head, detail, col in [
        (0.84, "Random", "Sample 100 unique IDs per seed", MUTED),
        (0.5, "BM25", "Porter stems and inverted lists", BLUE),
        (0.16, "E5-small-v2", "Normalized vectors and exact search", GREEN),
    ]:
        box(0.30, y - 0.126, 0.387, 0.252, head, detail, col)
        arrow(0.226, 0.5, 0.294, y)
        arrow(0.693, y, 0.772, 0.5)
    box(
        0.778,
        0.31,
        0.206,
        0.38,
        "Top 100 per query",
        "Compare with qrels\nnDCG@10\nRecall@100",
    )
    export(
        f,
        "01_pipeline",
        "The five random runs use separate seeds. BM25 and E5 use fixed settings with no FiQA fine-tuning.",
    )


def data():
    corpus, queries, _ = read_data(False)
    f, axs = canvas(
        "How long are the questions and passages?",
        "Whitespace-delimited words across the complete FiQA snapshot.",
    )
    for ax, items, name, step, cap, color in zip(
        axs,
        [queries, corpus],
        ["Questions", "Passages"],
        [2, 25],
        [32, 600],
        [BLUE, GREEN],
    ):
        words = np.asarray([len(t.split()) for t in items.values()])
        edges = np.arange(0, cap + step * 2, step)
        counts, _ = np.histogram(np.minimum(words, cap), edges)
        ax.bar(
            edges[:-1],
            100 * counts / len(items),
            step * 0.91,
            align="edge",
            color=color,
        )
        ax.axvline(np.median(words), ls="--", lw=1.7, color=NAVY)
        style(ax, f"{name}  (n = {len(items):,})")
        ax.set_xlabel("Words", labelpad=6)
        ax.set_ylabel("Share (%)")
        ticks = np.linspace(0, cap, 5).astype(int)
        ax.set_xticks(ticks, [str(x) for x in ticks[:-1]] + [str(cap) + "+"])
        ax.text(
            0.98,
            0.92,
            f"Median   {np.median(words):.0f}\nP95   {np.percentile(words, 95):.0f}",
            ha="right",
            va="top",
            transform=ax.transAxes,
            linespacing=1.5,
        )
    tok = load(OUT / "token_stats.json")["corpus"]
    export(
        f,
        "02_lengths",
        f"Dashes mark medians. E5 counts tokens separately and truncates {tok['truncated']:,} passages ({tok['fraction']:.2%}) at 512 tokens.",
    )


def charts():
    summary = read_table(OUT / "summary.csv")
    test = [r for r in summary if r["split"] == "test"]
    keys = ["ndcg_at_10", "recall_at_100"]
    names = ["nDCG@10", "Recall@100"]
    f, axs = canvas(
        "E5 leads on both test metrics",
        "Mean scores across 648 questions. Higher values indicate better ranking or coverage.",
    )
    for ax, key, name in zip(axs, keys, names):
        bars(
            ax,
            name,
            ["Random", "BM25", "E5"],
            [float(r[key]) for r in test],
            [LIGHT, BLUE, GREEN],
            ".5f",
            0.82,
        )
    export(
        f,
        "03_main_results",
        "Random is the mean of five seeds. BM25 and E5 each use one fixed configuration. Both panels use the same scale.",
    )
    x = np.sort(
        [float(r["delta_ndcg_at_10"]) for r in read_table(OUT / "paired_test.csv")]
    )
    ci = read_table(OUT / "confidence_intervals.csv")
    f, (ax,) = canvas(
        "The average gain hides losses on individual questions",
        "Each bar shows one test question, sorted by its change in nDCG@10 from BM25 to E5.",
        1,
    )
    ax.bar(
        np.arange(len(x)), x, width=1, color=np.where(x > 0, GREEN, BLUE), linewidth=0
    )
    ax.axhline(0, color=NAVY, lw=0.9)
    ax.set_xlim(-1, len(x))
    ax.set_ylim(-1.1, 1.1)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylabel("E5 minus BM25")
    ax.set_xlabel("Question order")
    ax.text(
        0.08,
        0.12,
        "BM25 ranks better",
        color=BLUE,
        transform=ax.transAxes,
        weight="bold",
    )
    ax.text(
        0.81,
        0.85,
        "E5 ranks better",
        color=GREEN,
        transform=ax.transAxes,
        ha="right",
        weight="bold",
    )
    ax.text(0.35, 0.56, ci[0]["ties"] + " ties", ha="center", transform=ax.transAxes)
    export(
        f,
        "04_query_deltas",
        f"Mean change {x.mean():+.4f}. The paired 95% bootstrap interval is [{float(ci[0]['ci_low']):+.4f}, {float(ci[0]['ci_high']):+.4f}] across 2,000 resamples.",
    )
    f, (ax,) = canvas(
        "Which method wins on each question?",
        "Counts compare the two scores for the same test question. Ties include joint misses.",
        1,
    )
    f.subplots_adjust(left=0.17, top=0.68, bottom=0.22)
    left = np.zeros(2)
    for k, col, label in [
        ("bm25_wins", BLUE, "BM25 wins"),
        ("ties", "#dce5eb", "Tie"),
        ("e5_wins", GREEN, "E5 wins"),
    ]:
        vals = np.array([int(r[k]) for r in ci])
        rects = ax.barh([1, 0], vals, height=0.55, left=left, color=col, label=label)
        ax.bar_label(
            rects,
            label_type="center",
            color=NAVY if k == "ties" else "white",
            weight="bold",
            size=15,
        )
        left += vals
    ax.set_yticks([1, 0], names)
    ax.set_xlim(0, len(x))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False)
    ax.set_xlabel("Test questions")
    ax.set_xticks([0, 100, 200, 300, 400, 500, 600, 648])
    export(
        f,
        "05_wins",
        "A score difference of at most 10⁻¹² in absolute value counts as a tie. Each row sums to 648.",
    )
    groups = read_table(OUT / "length_groups.csv")
    cutoff = int(float(groups[0]["cutoff_words"]))
    f, axs = canvas(
        "Both length groups favor E5",
        "The development-set median fixes the cutoff. Group membership depends only on word count.",
    )
    for ax, key, name in zip(axs, keys, names):
        style(ax, name)
        for shift, m, c in [(-0.18, "bm25", BLUE), (0.18, "e5", GREEN)]:
            v = [float(row[key]) for row in groups if row["method"] == m]
            bars2 = ax.bar(
                np.arange(2) + shift, v, width=0.335, label=m.upper(), color=c
            )
            ax.bar_label(bars2, fmt="%.3f", padding=4, weight="bold")
        ax.set_xticks(
            [0, 1],
            [
                f"≤ {cutoff} words (n = {groups[0]['n']})",
                f"> {cutoff} words (n = {groups[-1]['n']})",
            ],
            fontsize=10.5,
        )
        ax.set_ylim(0, 0.87)
    axs[0].legend(loc="upper left", frameon=False, ncol=2)
    export(
        f,
        "06_query_length",
        "These are descriptive comparisons within the test set. Length alone does not establish query difficulty.",
    )
    perf = read_table(OUT / "efficiency.csv")
    f, axs = canvas(
        "What does a search cost?",
        "BM25 uses the CPU. E5 uses the GPU for encoding and scoring, then sorts on the CPU.",
    )
    for ax, key, name in zip(
        axs,
        ["build_or_load_s", "mean_ms"],
        ["Index or cache setup (seconds)", "Mean single-query latency (ms)"],
    ):
        bars(
            ax,
            name,
            [r["method"] for r in perf],
            [float(r[key]) for r in perf],
            [BLUE, GREEN],
            ".2f",
        )
    export(
        f,
        "07_efficiency",
        f"E5 setup mode: {perf[1]['mode']}. Each method answers the same 100 dev questions after 10 warm-ups. Top 100, no file output.",
    )
    stop = read_table(OUT / "ablation_dev.csv")
    f, axs = canvas(
        "Removing stopwords slightly raises dev scores",
        "Only the development set was used. The main BM25 baseline retains stopwords.",
    )
    for ax, key, name in zip(axs, keys, names):
        bars(
            ax,
            name,
            ["Original", "Filtered"],
            [float(r[key]) for r in stop],
            [BLUE, MUTED],
            ".5f",
        )
    export(
        f,
        "08_stopwords",
        "The filtered run removes a fixed list of 39 words before stemming in both questions and passages.",
    )


if __name__ == "__main__":
    pipeline()
    data()
    charts()
