"""Offline passage search. Both interfaces use the same rankers as evaluation."""

import argparse

from src.bm25 import BM25
from src.dataset import read_corpus
from src.dense import Dense


class Engine:
    def __init__(self, device="auto"):
        self.device = device
        self.corpus = read_corpus()
        self.bm = None
        self.dense = None

    def query(self, text, method="both", k=10):
        text = " ".join(text.split())
        if not text or not 1 <= k <= 100 or method not in ("bm25", "e5", "both"):
            raise ValueError(
                "Enter a question, choose bm25/e5/both, and set k between 1 and 100."
            )
        results = {}
        if method in ("bm25", "both"):
            if self.bm is None:
                self.bm = BM25(self.corpus)
            results["BM25"] = self.bm.search(text, k)
        if method in ("e5", "both"):
            if self.dense is None:
                self.dense = Dense(self.corpus, self.device)
            results["E5"] = self.dense.query(text, k)
        return results


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--query")
    p.add_argument("--method", choices=["both", "bm25", "e5"], default="both")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--full", action="store_true", help="Include entire passages")
    args = p.parse_args()
    engine = Engine(args.device)
    if args.query is None:
        print(
            "FiQA passage search. Type /quit to exit, /bm25, /e5 or /both to switch methods."
        )
    while True:
        text = args.query if args.query is not None else input("Question > ").strip()
        if args.query is None:
            if text in ("/quit", "/exit"):
                return
            if text in ("/bm25", "/both", "/e5"):
                args.method = text[1:]
                continue
            if not text:
                print("Please enter a question.")
                continue
        hits = engine.query(text, args.method, args.top_k)
        for i in range(args.top_k):
            for name, ranking in hits.items():
                did, score = ranking[i]
                passage = engine.corpus[did] or "[empty passage]"
                if not args.full and len(passage) > 280:
                    passage = passage[:280] + "…"
                print(f"{i + 1:>2}  {name:<5}  ID {did:<8}  {score:.5f}  {passage}")
        if args.query is not None:
            return


if __name__ == "__main__":
    try:
        cli()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc))
    except (KeyboardInterrupt, EOFError):
        pass
