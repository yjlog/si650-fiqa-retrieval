"""Full-corpus FiQA retrieval: data audit, fixed baselines, and E5 evaluation."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import platform
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import nltk
from nltk.stem import PorterStemmer

from fetch_assets import DATA_URL, MODEL_ID

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
ARCHIVE = ROOT / "data" / "fiqa.zip"
SEEDS = (13, 23, 37, 53, 71)
COUNTS = {"train": (5500, 14166), "dev": (500, 1238), "test": (648, 1706)}
K1, B, DEPTH, MAX_LEN = 1.2, 0.75, 100, 512
STEMMER = PorterStemmer()
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_data():
    manifest = {"source": DATA_URL, "archive_sha256": sha(ARCHIVE.read_bytes()),
                "archive_file_utc": datetime.fromtimestamp(ARCHIVE.stat().st_mtime, timezone.utc).isoformat(),
                "members": {}}
    stats = {"splits": {}}
    with ZipFile(ARCHIVE) as bundle:
        def read(name):
            b = bundle.read("fiqa/" + name)
            manifest["members"][name] = {"bytes": len(b), "sha256": sha(b)}
            return b.decode("utf-8")

        def texts(name):
            items = [json.loads(line) for line in read(name).splitlines()]
            result = {}
            for row in items:
                did = str(row["_id"])
                if did in result:
                    raise ValueError(f"Duplicate ID in {name}: {did}")
                result[did] = " ".join(" ".join((row.get("title") or "", row.get("text") or "")).split())
            return dict(sorted(result.items())), sum(bool((r.get("title") or "").strip()) for r in items)

        corpus, titles = texts("corpus.jsonl")
        queries, query_titles = texts("queries.jsonl")
        seen = set()
        qrels = {}
        for split, (expected_queries, expected_pairs) in COUNTS.items():
            positive = defaultdict(set)
            rows = csv.DictReader(io.StringIO(read(f"qrels/{split}.tsv")), delimiter="\t")
            for row in rows:
                qid, did = row["query-id"], row["corpus-id"]
                if qid not in queries or did not in corpus or int(row["score"]) != 1 or did in positive[qid]:
                    raise ValueError(f"Invalid or duplicate qrel in {split}: {row}")
                positive[qid].add(did)
            pairs = sum(map(len, positive.values()))
            if (len(positive), pairs) != (expected_queries, expected_pairs) or seen & positive.keys():
                raise ValueError(f"Unexpected split counts or overlap: {split}")
            seen.update(positive)
            qrels[split] = dict(sorted(positive.items()))
            stats["splits"][split] = {"queries": len(positive), "positive_pairs": pairs,
                                      "positives_per_query": pairs / len(positive)}
    if len(corpus) != 57638 or len(queries) != 6648 or seen != set(queries):
        raise ValueError("Unexpected corpus or query coverage")
    def measure(values, title_count):
        lengths = [len(v.split()) for v in values]
        return {"records": len(values), "nonempty_titles": title_count,
                "empty": lengths.count(0), "duplicate_text_records": len(values) - len(set(values)),
                "mean_words": statistics.mean(lengths), "median_words": statistics.median(lengths),
                "max_words": max(lengths)}
    stats["corpus"] = measure(list(corpus.values()), titles)
    stats["queries"] = measure(list(queries.values()), query_titles)
    save_json(OUT / "data_stats.json", stats)
    save_json(OUT / "data_manifest.json", manifest)
    return corpus, queries, qrels


def metrics(ranking, relevant):
    if len(ranking) != len(set(ranking)):
        raise ValueError("Ranking contains duplicate IDs")
    if not relevant:
        raise ValueError("Evaluation requires at least one positive qrel per query")
    gain = sum(1 / math.log2(i + 2) for i, did in enumerate(ranking[:10]) if did in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
    return gain / ideal, len(set(ranking[:100]) & relevant) / len(relevant)


def check_metrics():
    positive = {"a", "b"}
    assert abs(metrics(["a", "x", "b"], positive)[0] - 1.5 / (1 + 1 / math.log2(3))) < 1e-12
    assert metrics(["a", "x"], positive)[1] == 0.5
    assert metrics(["a", "b"], positive) == (1, 1)
    assert metrics([], positive) == metrics(["x"], positive) == (0, 0)
    try:
        metrics(["a", "a"], positive)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicates must not receive credit")


@lru_cache(maxsize=150000)
def stem(term):
    return STEMMER.stem(term)


def tokens(text):
    return [stem(t) for t in TOKEN.findall(text.casefold())]


class BM25:
    def __init__(self, corpus):
        self.ids = list(corpus)
        posting = defaultdict(list)
        lengths = []
        for i, doc in enumerate(corpus.values()):
            words = tokens(doc)
            lengths.append(len(words))
            for term, count in Counter(words).items():
                posting[term].append((i, count))
        lengths = np.asarray(lengths)
        norm = K1 * (1 - B + B * lengths / lengths.mean())
        self.posting = {}
        for term, pairs in posting.items():
            doc, tf = np.asarray(pairs, dtype=np.int32).T
            idf = math.log1p((len(self.ids) - len(doc) + 0.5) / (len(doc) + 0.5))
            self.posting[term] = doc, idf * tf * (K1 + 1) / (tf + norm[doc])

    def __call__(self, _qid, query):
        scores = np.zeros(len(self.ids), dtype=np.float64)
        for term, count in Counter(tokens(query)).items():
            if term in self.posting:
                doc, weight = self.posting[term]
                scores[doc] += count * weight
        # Corpus order is lexical string-ID order, so ties are deterministic.
        order = np.argsort(-scores, kind="stable")[:DEPTH]
        return [(self.ids[i], float(scores[i])) for i in order]


def evaluate(name, split, retrieve, corpus, queries, qrels):
    start = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    measures = []
    with gzip.open(OUT / f"{split}_{name}.jsonl.gz", "wt", encoding="utf-8") as ranks, \
            (OUT / f"{split}_{name}_per_query.csv").open("w", newline="", encoding="utf-8") as details:
        writer = csv.writer(details)
        writer.writerow(["query_id", "ndcg_at_10", "recall_at_100"])
        for qid, relevant in qrels.items():
            ranked = retrieve(qid, queries[qid])
            ids = [d for d, _ in ranked]
            if len(ids) != DEPTH or not set(ids) <= corpus.keys():
                raise ValueError(f"Invalid run for {name}/{split}/{qid}")
            if any(not math.isfinite(s) for _, s in ranked):
                raise ValueError(f"Nonfinite score for {name}/{split}/{qid}")
            score = metrics(ids, relevant)
            measures.append(score)
            writer.writerow([qid, *score])
            ranks.write(json.dumps({"query_id": qid, "results": ranked}) + "\n")
    result = dict(zip(["ndcg_at_10", "recall_at_100"], map(statistics.mean, zip(*measures))))
    result.update(queries=len(measures), run_seconds=round(time.perf_counter() - start, 3))
    print(split, name, result, flush=True)
    return result


def baseline(corpus, queries, qrels):
    t = time.perf_counter()
    bm25 = BM25(corpus)
    output = {"index_seconds": round(time.perf_counter() - t, 3), "splits": {},
              "config": {"k1": K1, "b": B, "seeds": SEEDS, "depth": DEPTH,
                         "numpy": np.__version__, "nltk": nltk.__version__,
                         "python": platform.python_version(), "platform": platform.system()}}
    ids = list(corpus)
    for split in ("dev", "test"):
        results = output["splits"][split] = {}
        results["bm25"] = evaluate("bm25", split, bm25, corpus, queries, qrels[split])
        runs = {}
        for seed in SEEDS:
            rng = random.Random(seed)
            def draw(_qid, _query):
                return [(did, float(DEPTH - i)) for i, did in enumerate(rng.sample(ids, DEPTH))]
            runs[seed] = evaluate(f"random_{seed}", split, draw, corpus, queries, qrels[split])
        results["random_runs"] = runs
        results["random"] = {
            key: {"mean": statistics.mean(r[key] for r in runs.values()),
                  "sample_sd": statistics.stdev(r[key] for r in runs.values())}
            for key in ("ndcg_at_10", "recall_at_100")}
    save_json(OUT / "baseline_metrics.json", output)


def dense(corpus, queries, qrels, device, batch_size):
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    folder = ROOT / "models" / "e5-small-v2"
    source = json.loads((folder / "source.json").read_text())
    if source["model"] != MODEL_ID:
        raise ValueError("Unexpected checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    model.eval().to(device)
    if device == "cuda":
        model.half()

    @torch.inference_mode()
    def encode(texts, prefix):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            data = tokenizer([prefix + texts[i] for i in batch], padding=True, truncation=True,
                             max_length=MAX_LEN, return_tensors="pt").to(device)
            hidden = model(**data).last_hidden_state.float()
            mask = data["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            vectors[batch] = torch.nn.functional.normalize(mean, dim=1).cpu().numpy()
            if len(order) > 10000 and (start == 0 or start // batch_size % 50 == 0):
                print(f"Encoded {min(start + batch_size, len(order)):,}/{len(order):,}", flush=True)
        if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
            raise ValueError("Invalid embeddings")
        return vectors

    t = time.perf_counter()
    docs = encode(list(corpus.values()), "passage: ")
    output = {"corpus_encode_seconds": round(time.perf_counter() - t, 3), "splits": {},
              "config": {**source, "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                         "batch_size": batch_size, "max_tokens": MAX_LEN, "depth": DEPTH,
                         "torch": torch.__version__, "transformers": transformers.__version__,
                         "encoder_dtype": str(next(model.parameters()).dtype), "pool_and_search_dtype": "float32"}}
    ids = list(corpus)
    docs_device = torch.from_numpy(docs).to(device)
    for split in ("dev", "test"):
        qids = list(qrels[split])
        t = time.perf_counter()
        qvec = encode([queries[qid] for qid in qids], "query: ")
        encode_seconds = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        ranked = {}
        with torch.inference_mode():
            for start in range(0, len(qids), 32):
                batch_scores = (torch.from_numpy(qvec[start:start + 32]).to(device) @ docs_device.T).cpu().numpy()
                for qid, row in zip(qids[start:start + 32], batch_scores):
                    order = np.argsort(-row, kind="stable")[:DEPTH]
                    ranked[qid] = [(ids[i], float(row[i])) for i in order]
        seconds = round(time.perf_counter() - t, 3)
        result = evaluate("e5", split, lambda qid, _: ranked[qid], corpus, queries, qrels[split])
        result.update(query_encode_seconds=encode_seconds, search_seconds=seconds)
        output["splits"][split] = result
    save_json(OUT / "e5_metrics.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["audit", "baselines", "e5", "all"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    check_metrics()
    data = read_data()
    print("Metric checks and full FiQA audit passed.", flush=True)
    if args.method in {"baselines", "all"}:
        baseline(*data)
    if args.method in {"e5", "all"}:
        dense(*data, args.device, args.batch_size)
