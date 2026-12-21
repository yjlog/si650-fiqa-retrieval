import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from nltk.stem import PorterStemmer

from .common import CFG, DEPTH

K1, B = CFG["k1"], CFG["b"]
STEMMER = PorterStemmer()
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


@lru_cache(maxsize=150000)
def stem(term):
    return STEMMER.stem(term)


def tokens(text, stop=frozenset()):
    return [stem(t) for t in TOKEN.findall(text.casefold()) if t not in stop]


class BM25:
    def __init__(self, corpus, stop=frozenset()):
        self.stop = stop
        self.ids = list(corpus)
        posting = defaultdict(list)
        lengths = []
        for i, doc in enumerate(corpus.values()):
            words = tokens(doc, self.stop)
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

    def search(self, query, k=DEPTH):
        scores = np.zeros(len(self.ids), dtype=np.float64)
        for term, count in Counter(tokens(query, self.stop)).items():
            if term in self.posting:
                doc, weight = self.posting[term]
                scores[doc] += count * weight
        # Corpus order is lexical string-ID order, so ties are deterministic.
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[i], float(scores[i])) for i in order]
