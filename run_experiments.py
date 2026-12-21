"""Run the locked dev and test comparisons, then the dev-only ablation."""

import argparse
import gzip
import json
import platform
import subprocess
import sys
import time

import nltk
import numpy as np
import torch

from src.bm25 import BM25
from src.common import CFG, DEPTH, OUT, ROOT, SEEDS, dump, now, sha, table
from src.dataset import read_data
from src.dense import Dense
from src.evaluation import check_metrics, metrics
from src.random_retriever import sample_rankings


def record(split, method, ranks, truth, corpus, seed="", folder=OUT):
    if len(ranks) != len(truth):
        raise ValueError("Incomplete run")
    name = method + (f"_{seed}" if seed != "" else "")
    path = folder / "runs" / f"{split}_{name}.jsonl.gz"
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with gzip.open(path, "wt", encoding="utf8") as f:
        for (qid, rel), ranking in zip(truth.items(), ranks):
            ids = [x for x, _ in ranking]
            scores = [x for _, x in ranking]
            if (
                len(ids) != DEPTH
                or not set(ids) <= corpus.keys()
                or not np.isfinite(scores).all()
                or any(a < b for a, b in zip(scores, scores[1:]))
            ):
                raise ValueError(f"Invalid ranking for {split}/{name}/{qid}")
            a, b = metrics(ids, rel)
            rows.append(
                dict(
                    split=split,
                    method=method,
                    seed=seed,
                    query_id=qid,
                    n_relevant=len(rel),
                    ndcg_at_10=a,
                    recall_at_100=b,
                )
            )
            f.write(
                json.dumps(dict(query_id=qid, results=ranking), separators=(",", ":"))
                + "\n"
            )
    print(
        split,
        name,
        np.mean([[r["ndcg_at_10"], r["recall_at_100"]] for r in rows], axis=0),
        flush=True,
    )
    return rows


def token_stats(model, corpus, queries):
    stats = {}
    for name, prefix, items in [
        ("corpus", "passage: ", corpus),
        ("queries", "query: ", queries),
    ]:
        texts = list(items.values())
        lengths = []
        for i in range(0, len(texts), 512):
            batch = model.tokenizer(
                [prefix + t for t in texts[i : i + 512]],
                truncation=False,
                verbose=False,
                return_length=True,
            )
            lengths.extend(batch["length"])
        x = np.asarray(lengths)
        n = int((x > CFG["max_tokens"]).sum())
        stats[name] = dict(
            n=len(x),
            mean=float(x.mean()),
            median=float(np.median(x)),
            p95=float(np.percentile(x, 95)),
            maximum=int(x.max()),
            truncated=n,
            fraction=n / len(x),
        )
        table(
            OUT / f"{name}_tokens.csv",
            ({"id": k, "tokens": v} for k, v in zip(items, lengths)),
        )
    dump(OUT / "token_stats.json", stats)


def benchmark(models, queries):
    results = []
    for name, model, build, size in models:
        times = []
        for i, q in enumerate(queries[:110]):
            t = time.perf_counter()
            if name == "BM25":
                model.search(q)
            else:
                model.search([q])
            if i >= 10:
                times.append((time.perf_counter() - t) * 1000)
        results.append(
            dict(
                method=name,
                build_or_load_s=build,
                mode="build" if name == "BM25" or model.built else "cache load",
                payload_bytes=size,
                warm_queries=len(times),
                mean_ms=np.mean(times),
                median_ms=np.median(times),
                p95_ms=np.percentile(times, 95),
            )
        )
    table(OUT / "efficiency.csv", results)


def main(device, rebuild):
    check_metrics()
    corpus, queries, qrels = read_data()
    started = now()
    manifest = dict(
        start_utc=started,
        python=platform.python_version(),
        platform=platform.system(),
        cpu=platform.processor(),
        numpy=np.__version__,
        nltk=nltk.__version__,
        config=CFG,
    )
    if (ROOT / ".git").exists():
        manifest["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    manifest["source_hashes"] = {
        p.name: sha(p.read_bytes())
        for p in [ROOT / "run_experiments.py", *sorted((ROOT / "src").glob("*.py"))]
    }
    print("Building BM25 and E5", flush=True)
    t = time.perf_counter()
    bm = BM25(corpus)
    btime = time.perf_counter() - t
    t = time.perf_counter()
    dense = Dense(corpus, device, rebuild)
    etime = time.perf_counter() - t
    manifest.update(
        encoder=dense.meta,
        cache_rebuilt=dense.built,
        document_stage_s=dense.cache_seconds,
        gpu=torch.cuda.get_device_name(0) if dense.device == "cuda" else None,
    )
    dump(OUT / "run.json", manifest)
    log = []
    rows = []
    ids = list(corpus)
    for split in ["dev", "test"]:
        truth = qrels[split]
        questions = [queries[q] for q in truth]
        tasks = [
            ("random", s, lambda s=s: sample_rankings(ids, len(truth), s))
            for s in SEEDS
        ]
        tasks.extend(
            [
                ("bm25", "", lambda: [bm.search(q) for q in questions]),
                ("e5", "", lambda: dense.search(questions, remember=True)),
            ]
        )
        if split == "dev":
            ablation = BM25(corpus, frozenset(CFG["stopwords"]))
            tasks.append(
                ("bm25_stop", "", lambda: [ablation.search(q) for q in questions])
            )
        for name, seed, retrieve in tasks:
            start = now()
            t = time.perf_counter()
            rankings = retrieve()
            seconds = time.perf_counter() - t
            rows.extend(record(split, name, rankings, truth, corpus, seed))
            log.append(
                dict(
                    method=name,
                    seed=seed,
                    split=split,
                    queries=len(truth),
                    start_utc=start,
                    retrieval_s=seconds,
                    end_utc=now(),
                    status="ok",
                )
            )
        if split == "dev":
            del ablation
    dense.save_queries()
    table(OUT / "per_query.csv", rows)
    table(OUT / "experiment_log.csv", log)
    benchmark(
        [
            (
                "BM25",
                bm,
                btime,
                sum(a.nbytes + b.nbytes for a, b in bm.posting.values()),
            ),
            ("E5", dense, etime, dense.size),
        ],
        [queries[q] for q in qrels["dev"]],
    )
    token_stats(dense, corpus, queries)
    manifest["end_utc"] = now()
    dump(OUT / "run.json", manifest)
    print("Retrieval, timing and token audit complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Also run independent verification, analysis and export figures",
    )
    args = parser.parse_args()
    main(args.device, args.rebuild)
    if args.all:
        for name in ("analyze.py", "generate_figures.py"):
            subprocess.run([sys.executable, str(ROOT / name)], check=True, cwd=ROOT)
