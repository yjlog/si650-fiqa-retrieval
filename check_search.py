"""Check interactive rankings against stored offline runs on the original device."""

import argparse
import gzip
import json

from search import Engine
from src.common import OUT
from src.dataset import read_data


def main(device, k):
    engine = Engine(device)
    _, queries, _ = read_data(save=False)
    changes = []
    checked = 0
    for split in ("dev", "test"):
        for name in ("bm25", "e5"):
            changed = 0
            with gzip.open(
                OUT / "runs" / f"{split}_{name}.jsonl.gz", "rt", encoding="utf8"
            ) as f:
                for row in map(json.loads, f):
                    qid = row["query_id"]
                    ranks = engine.query(queries[qid], name, k)[name.upper()]
                    if name == "e5" and queries[qid] not in engine.dense.query_cache:
                        raise RuntimeError(
                            "Build embeddings with run_experiments.py on this device first."
                        )
                    expected = row["results"][:k]
                    checked += 1
                    if [d for d, _ in ranks] != [d for d, _ in expected]:
                        changed += 1
                        changes.append((split, name, qid))
            print(split, name, "changed:", changed, flush=True)
    print("Checked", checked, "rankings. Differences:", changes[:15])
    if changes:
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--k", type=int, choices=range(1, 101), default=10, metavar="1..100")
    args = p.parse_args()
    main(args.device, args.k)
