import random

from .common import DEPTH


def sample_rankings(ids, n, seed):
    rng = random.Random(seed)
    return [
        [(did, float(DEPTH - i)) for i, did in enumerate(rng.sample(ids, DEPTH))]
        for _ in range(n)
    ]
