import csv
import io
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from zipfile import ZipFile

import numpy as np

from fetch_assets import DATA_URL

from .common import ARCHIVE, OUT, archive_check, dump, sha

COUNTS = {"train": (5500, 14166), "dev": (500, 1238), "test": (648, 1706)}


def normalize(row):
    return " ".join(" ".join((row.get("title") or "", row.get("text") or "")).split())


def read_corpus():
    archive_check()
    with ZipFile(ARCHIVE) as bundle:
        rows = [json.loads(line) for line in bundle.open("fiqa/corpus.jsonl")]
    return dict(sorted((str(r["_id"]), normalize(r)) for r in rows))


def read_data(save=True):
    archive_check()
    manifest = {
        "source": DATA_URL,
        "archive_sha256": sha(ARCHIVE.read_bytes()),
        "archive_file_utc": datetime.fromtimestamp(
            ARCHIVE.stat().st_mtime, timezone.utc
        ).isoformat(),
        "members": {},
    }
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
                result[did] = normalize(row)
            return dict(sorted(result.items())), sum(
                bool((r.get("title") or "").strip()) for r in items
            )

        corpus, titles = texts("corpus.jsonl")
        queries, query_titles = texts("queries.jsonl")
        seen = set()
        qrels = {}
        for split, (expected_queries, expected_pairs) in COUNTS.items():
            positive = defaultdict(set)
            rows = csv.DictReader(
                io.StringIO(read(f"qrels/{split}.tsv")), delimiter="\t"
            )
            for row in rows:
                qid, did = row["query-id"], row["corpus-id"]
                if (
                    qid not in queries
                    or did not in corpus
                    or int(row["score"]) != 1
                    or did in positive[qid]
                ):
                    raise ValueError(f"Invalid or duplicate qrel in {split}: {row}")
                positive[qid].add(did)
            pairs = sum(map(len, positive.values()))
            if (len(positive), pairs) != (
                expected_queries,
                expected_pairs,
            ) or seen & positive.keys():
                raise ValueError(f"Unexpected split counts or overlap: {split}")
            seen.update(positive)
            qrels[split] = dict(sorted(positive.items()))
            stats["splits"][split] = {
                "queries": len(positive),
                "positive_pairs": pairs,
                "positives_per_query": pairs / len(positive),
            }
    if len(corpus) != 57638 or len(queries) != 6648 or seen != set(queries):
        raise ValueError("Unexpected corpus or query coverage")

    def measure(values, title_count):
        lengths = [len(v.split()) for v in values]
        chars = np.asarray(list(map(len, values)))
        return {
            "records": len(values),
            "nonempty_titles": title_count,
            "empty": lengths.count(0),
            "duplicate_text_records": len(values) - len(set(values)),
            "mean_words": statistics.mean(lengths),
            "median_words": statistics.median(lengths),
            "p95_words": float(np.percentile(lengths, 95)),
            "max_words": max(lengths),
            "characters": dict(
                zip(
                    ["mean", "median", "p95", "max"],
                    map(
                        float,
                        [
                            chars.mean(),
                            *np.percentile(chars, [50, 95, 100]),
                        ],
                    ),
                )
            ),
        }

    stats["corpus"] = measure(list(corpus.values()), titles)
    stats["queries"] = measure(list(queries.values()), query_titles)
    if save:
        dump(OUT / "data_stats.json", stats)
        dump(OUT / "data_manifest.json", manifest)
    return corpus, queries, qrels
