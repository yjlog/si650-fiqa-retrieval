"""Independently audit saved rankings and summarize selected test cases."""
import csv
import gzip
import json
from collections import Counter

import numpy as np

from experiment import ARCHIVE, OUT, SEEDS, read_data, save_json


def load_run(path, corpus, qrels):
    ranks = {}
    summary = []
    weights = 1 / np.log2(np.arange(2, 12))
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            qid, docs = row["query_id"], row["results"]
            ids = [doc for doc, _ in docs]
            scores = [score for _, score in docs]
            assert qid not in ranks and len(ids) == len(set(ids)) == 100
            assert all(doc in corpus for doc in ids)
            assert np.isfinite(scores).all() and all(a >= b for a, b in zip(scores, scores[1:]))
            ranks[qid] = ids
    assert ranks.keys() == qrels.keys()
    for qid, ids in ranks.items():
        rel = qrels[qid]
        hits = np.isin(ids, sorted(rel))
        summary.append([qid, np.dot(hits[:10], weights) / weights[:min(len(rel), 10)].sum(),
                        hits.sum() / len(rel)])
    return ranks, summary


def main():
    assert ARCHIVE.is_file()
    corpus, queries, qrels = read_data()
    methods = ["bm25", "e5"] + [f"random_{s}" for s in SEEDS]
    summaries = {}
    compare = {}
    for split in ("dev", "test"):
        for method in methods:
            name = f"{split}_{method}"
            ranks, summary = load_run(OUT / f"{name}.jsonl.gz", corpus, qrels[split])
            with (OUT / f"{name}_per_query.csv").open(newline="", encoding="utf-8") as file:
                saved = list(csv.DictReader(file))
            assert [r["query_id"] for r in saved] == [r[0] for r in summary]
            values = np.asarray([r[1:] for r in summary])
            assert np.allclose(values, [[float(r["ndcg_at_10"]), float(r["recall_at_100"])] for r in saved], atol=1e-12, rtol=0)
            summaries[name] = {"n": len(values), "means": values.mean(axis=0).tolist(),
                               "hit_queries_top10": int(np.count_nonzero(values[:, 0])),
                               "hit_queries_top100": int(np.count_nonzero(values[:, 1]))}
            if split == "test" and method in {"bm25", "e5"}:
                compare[method] = ranks, values
    changes = compare["e5"][1] - compare["bm25"][1]
    delta = {"mean": changes.mean(axis=0).tolist(),
             "higher": (changes > 1e-12).sum(axis=0).tolist(),
             "lower": (changes < -1e-12).sum(axis=0).tolist(),
             "tied": (np.abs(changes) <= 1e-12).sum(axis=0).tolist()}

    def record(qid, did, rank):
        return {"doc_id": did, "rank": rank, "positive_qrel": did in qrels["test"][qid],
                "text_preview": corpus[did][:400]}

    cases = {}
    for qid in ("8", "15", "620", "594"):
        cases[qid] = {"query": queries[qid], "positive_ids": sorted(qrels["test"][qid]),
                      "example_positive": record(qid, sorted(qrels["test"][qid])[0], None)}
        for method, (ranks, _) in compare.items():
            ids = ranks[qid]
            hits = [record(qid, did, i) for i, did in enumerate(ids, 1) if did in qrels["test"][qid]]
            cases[qid][method] = {"top": record(qid, ids[0], 1), "positive_hits": hits}
    output = {"runs": summaries, "e5_minus_bm25": delta, "cases": cases,
              "empty_positive_pairs": {s: sum(not corpus[d] for rel in v.values() for d in rel)
                                       for s, v in qrels.items()}}
    save_json(OUT / "analysis.json", output)
    print(f"Verified {len(summaries)} full-coverage runs. Test deltas: {delta}")


if __name__ == "__main__":
    main()
