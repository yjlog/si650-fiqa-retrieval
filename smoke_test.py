"""Test offline CPU search and cache reload on a 100-document fixture."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from src.bm25 import BM25
from src.dataset import read_corpus
from src.dense import Dense


def run():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    corpus = dict(list(read_corpus().items())[:100])
    text = "How do I invest in bonds?"
    assert len(BM25(corpus).search(text, 10)) == 10
    with TemporaryDirectory() as tmp, patch("src.dense.CACHE", Path(tmp)):
        a = Dense(corpus, "cpu")
        r = a.search([text], 10, remember=True)[0]
        a.save_queries()
        b = Dense(corpus, "cpu")
        assert not b.built and text in b.query_cache
        assert np.array_equal(a.docs.numpy(), b.docs.numpy())
        assert b.query(text, 10) == r
        assert len(b.query("What is a stock?", 5)) == 5
        print("CPU search and cache round trip passed on 100 documents.")


if __name__ == "__main__":
    run()
