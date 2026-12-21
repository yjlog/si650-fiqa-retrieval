import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from search import Engine
from src.analysis import paired, verify
from src.bm25 import BM25, tokens
from src.common import CFG
from src.dataset import normalize
from src.dense import validate_vectors
from src.evaluation import metrics
from src.random_retriever import sample_rankings


class TestMetrics(unittest.TestCase):
    def test_ranks(self):
        ndcg, recall = metrics(["a", "x", "b"], {"a", "b"})
        self.assertAlmostEqual(ndcg, 1.5 / (1 + 1 / math.log2(3)))
        self.assertEqual(recall, 1)

    def test_boundaries(self):
        a, b = metrics(list(range(101)), {9, 10, 99, 100})
        self.assertAlmostEqual(
            a, (1 / math.log2(11)) / sum(1 / math.log2(i + 2) for i in range(4))
        )
        self.assertEqual(b, 0.75)

    def test_empty(self):
        self.assertEqual(metrics([], {"a"}), (0, 0))
        with self.assertRaises(ValueError):
            metrics([], set())

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            metrics(["x", "x"], {"x"})

    def test_bootstrap(self):
        rows = list(paired(np.array([[1.0, -1.0]] * 5)))
        self.assertEqual(rows[0]["ci_low"], 1)
        self.assertEqual(rows[1]["bm25_wins"], 5)

    def test_run_check(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "x.gz"
            docs = {str(i): "" for i in range(100)}
            good = sorted((k, 1) for k in docs)
            for j, items in enumerate(
                [
                    good,
                    good[::-1],
                    good[:-1],
                    good[:99] + good[:1],
                    good[:-1] + [("unknown", 0)],
                ]
            ):
                with gzip.open(p, "wt") as f:
                    json.dump(dict(query_id="q", results=items), f)
                if j == 0:
                    ranks, values = verify(p, docs, {"q": {"0"}})
                    self.assertEqual(values.tolist(), [[1.0, 1.0]])
                else:
                    with self.assertRaises(ValueError):
                        verify(p, docs, {"q": {"0"}})


class TestRetrieval(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(
            normalize({"title": "  IRA", "text": "401(k)   $40"}), "IRA 401(k) $40"
        )

    def test_tokens(self):
        self.assertEqual(
            tokens("IRA 401(k) SEC not"), ["ira", "401", "k", "sec", "not"]
        )
        self.assertEqual(tokens("the TAXES", set(CFG["stopwords"])), ["tax"])

    def test_query_tf_and_ties(self):
        bm = BM25({"1": "loan", "20": "loan", "3": "gold"})
        once = bm.search("loan")
        self.assertEqual([k for k, _ in once], ["1", "20", "3"])
        self.assertAlmostEqual(bm.search("loan loan")[0][1], 2 * once[0][1])

    def test_random(self):
        a = sample_rankings(list(range(200)), 2, 13)
        self.assertEqual(a, sample_rankings(list(range(200)), 2, 13))
        self.assertEqual(len({k for k, _ in a[0]}), 100)
        self.assertNotEqual(a[0], a[1])

    def test_vectors(self):
        v = np.eye(3, dtype=np.float32)
        validate_vectors(v, 3, 3)
        for bad in [v[:-1], v * 2, v.astype(float), v * np.nan]:
            with self.assertRaises(ValueError):
                validate_vectors(bad, 3, 3)

    def test_interactive(self):
        with patch("search.read_corpus", return_value={"1": "stocks", "2": "bonds"}):
            e = Engine()
            self.assertEqual(e.query("bond", "bm25", 1)["BM25"][0][0], "2")
            for q, k in [("", 4), (" ", 1), ("loan", 101), ("loan", 0)]:
                with self.assertRaises(ValueError):
                    e.query(q, "bm25", k)
