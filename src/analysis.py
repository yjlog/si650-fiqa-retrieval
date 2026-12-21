"""Recompute metrics independently from every saved top-100 ranking."""

import gzip
import json
import random

import numpy as np

from .common import CFG, DEPTH, OUT, ROOT, SEEDS, dump, load, read_table, table
from .dataset import read_data

METRICS = ("ndcg_at_10", "recall_at_100")
TOL = CFG["comparison_tolerance"]


def verify(path, corpus, truth):
    ranks = {}
    discount = 1 / np.log2(np.arange(2, 12))
    vals = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            q = r["query_id"]
            pairs = r["results"]
            ids = [x for x, _ in pairs]
            scores = [s for _, s in pairs]
            if (
                q in ranks
                or q not in truth
                or len(set(ids)) != DEPTH
                or len(ids) != DEPTH
                or not set(ids) <= corpus.keys()
            ):
                raise ValueError(f"Coverage or duplicate error at {path.name}/{q}")
            if not np.isfinite(scores).all() or pairs != sorted(
                pairs, key=lambda x: (-x[1], x[0])
            ):
                raise ValueError(f"Bad scores or tie order at {path.name}/{q}")
            ranks[q] = ids
            rel = truth[q]
            hit = np.array([doc in rel for doc in ids])
            vals[q] = [
                np.dot(hit[:10], discount) / discount[: len(rel)].sum(),
                hit.mean() * DEPTH / len(rel),
            ]
    if ranks.keys() != truth.keys():
        raise ValueError("Missing queries in " + path.name)
    return ranks, np.array([vals[q] for q in truth])


def paired(delta):
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    idx = rng.integers(0, len(delta), (CFG["bootstrap_iterations"], len(delta)))
    low, high = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5], axis=0)
    for i, key in enumerate(METRICS):
        v = delta[:, i]
        yield dict(
            metric=key,
            mean_difference=v.mean(),
            ci_low=low[i],
            ci_high=high[i],
            e5_wins=(v > TOL).sum(),
            ties=(abs(v) <= TOL).sum(),
            bm25_wins=(v < -TOL).sum(),
        )


def named(values, prefix=""):
    return {prefix + k: float(v) for k, v in zip(METRICS, values)}


def inspect_cases(corpus, queries, truth, ranks, rows):
    rng = random.Random(CFG["case_seed"])
    picked = {}
    for cat, choices in [
        ("e5_win", sorted(rows, key=lambda r: -r["delta_ndcg_at_10"])),
        ("bm25_win", sorted(rows, key=lambda r: r["delta_ndcg_at_10"])),
        (
            "both_zero",
            rng.sample(
                [r for r in rows if r["e5_ndcg_at_10"] == r["bm25_ndcg_at_10"] == 0], 5
            ),
        ),
        ("random", rng.sample(rows, 5)),
    ]:
        for r in choices[:5]:
            picked.setdefault(r["query_id"], []).append(cat)
    examples = []
    evidence = []
    for q, categories in picked.items():
        item = dict(
            group="+".join(categories),
            **next(r for r in rows if r["query_id"] == q),
            query=queries[q],
            positive_ids=" ".join(sorted(truth[q])),
        )
        docs = sorted(truth[q])
        for m in ("bm25", "e5"):
            ids = ranks[m][q]
            item[m + "_top10"] = " ".join(ids[:10])
            item[m + "_positive_ranks"] = " ".join(
                f"{x}={ids.index(x) + 1 if x in ids else '>100'}"
                for x in sorted(truth[q])
            )
            docs += ids[:10]
        examples.append(item)
        for doc in dict.fromkeys(docs):
            pos = {
                m + "_rank": (
                    ranks[m][q].index(doc) + 1 if doc in ranks[m][q] else ">100"
                )
                for m in ranks
            }
            evidence.append(
                dict(
                    query_id=q,
                    doc_id=doc,
                    label="positive" if doc in truth[q] else "unjudged",
                    **pos,
                    excerpt=corpus[doc][:450].rstrip(),
                )
            )
    table(OUT / "cases.csv", examples)
    table(OUT / "case_passages.csv", evidence)


def main():
    corpus, queries, qrels = read_data(save=False)
    saved = read_table(OUT / "per_query.csv")
    index = {(r["split"], r["method"], r["seed"], r["query_id"]): r for r in saved}
    if len(index) != len(saved):
        raise ValueError("Duplicate metric row")
    summary = []
    seeds = []
    test_ranks = {}
    runs = 0
    for split in ["dev", "test"]:
        truth = qrels[split]
        values = {}
        methods = ["bm25", "e5"] + (["bm25_stop"] if split == "dev" else [])
        for m, seed in [(m, "") for m in methods] + [("random", str(s)) for s in SEEDS]:
            name = m + ("_" + seed if seed else "")
            ranks, v = verify(OUT / "runs" / f"{split}_{name}.jsonl.gz", corpus, truth)
            runs += 1
            for q, actual in zip(truth, v):
                r = index.pop((split, m, seed, q))
                if (
                    int(r["n_relevant"]) != len(truth[q])
                    or max(abs(float(r[key]) - x) for key, x in zip(METRICS, actual))
                    > TOL
                    or not np.isfinite([float(r[key]) for key in METRICS]).all()
                ):
                    raise ValueError(f"Metric mismatch {split}/{name}/{q}")
            if split == "test" and not seed:
                test_ranks[m] = ranks
            values[name] = v
            if seed:
                seeds.append(dict(split=split, seed=seed, **named(v.mean(axis=0))))
        random_means = np.array(
            [values["random_" + str(s)].mean(axis=0) for s in SEEDS]
        )
        for m in ["random"] + methods:
            mean = (
                random_means.mean(axis=0) if m == "random" else values[m].mean(axis=0)
            )
            sd = random_means.std(axis=0, ddof=1) if m == "random" else ["", ""]
            summary.append(
                dict(
                    split=split,
                    method=m,
                    n=len(truth),
                    **named(mean),
                    sd_ndcg=sd[0],
                    sd_recall=sd[1],
                    **named(mean - values["bm25"].mean(axis=0), "delta_"),
                )
            )
    if index:
        raise ValueError("Unexpected metric rows")
    delta = values["e5"] - values["bm25"]
    paired_rows = [
        dict(
            query_id=q,
            words=len(queries[q].split()),
            **named(values["bm25"][i], "bm25_"),
            **named(values["e5"][i], "e5_"),
            **named(delta[i], "delta_"),
        )
        for i, q in enumerate(truth)
    ]
    cutoff = float(np.median([len(queries[q].split()) for q in qrels["dev"]]))
    short = np.array([r["words"] <= cutoff for r in paired_rows])
    groups = []
    for label, mask in [("short", short), ("long", ~short)]:
        for m in ["bm25", "e5"]:
            groups.append(
                dict(
                    group=label,
                    cutoff_words=cutoff,
                    n=mask.sum(),
                    method=m,
                    **named(values[m][mask].mean(axis=0)),
                )
            )
    table(OUT / "length_groups.csv", groups)
    table(OUT / "paired_test.csv", paired_rows)
    table(OUT / "confidence_intervals.csv", paired(delta))
    table(OUT / "summary.csv", summary)
    table(OUT / "random_seeds.csv", seeds)
    table(
        OUT / "ablation_dev.csv",
        [x for x in summary if x["split"] == "dev" and x["method"].startswith("bm25")],
    )
    inspect_cases(corpus, queries, truth, test_ranks, paired_rows)
    table(
        OUT / "data_examples.csv",
        [
            dict(
                query_id=q,
                query=queries[q],
                n_positive=len(truth[q]),
                doc_id=sorted(truth[q])[0],
                excerpt=corpus[sorted(truth[q])[0]][:350],
            )
            for q in ("594", "620", "753")
            if q in truth
        ],
    )
    table(
        OUT / "splits.csv",
        [
            dict(
                split=s,
                queries=len(t),
                positive_pairs=sum(map(len, t.values())),
                empty_positive_pairs=sum(not corpus[d] for v in t.values() for d in v),
            )
            for s, t in qrels.items()
        ],
    )
    baseline = load(ROOT / "results/baseline_metrics.json")["splits"]
    dense = load(ROOT / "results/e5_metrics.json")["splits"]
    diff = []
    for row in summary:
        m = row["method"]
        s = row["split"]
        if m == "bm25_stop":
            continue
        ref = dense[s] if m == "e5" else baseline[s][m]
        diff.append(
            dict(
                split=s,
                method=m,
                **{
                    k: row[k] - (ref[k]["mean"] if m == "random" else ref[k])
                    for k in METRICS
                },
            )
        )
    dump(
        OUT / "audit.json",
        dict(
            runs=runs,
            metric_rows=len(saved),
            ranked_pairs=DEPTH * len(saved),
            progress_check_deltas=diff,
        ),
    )
    print("Verified", runs, "runs and", len(saved), "query rows.")
