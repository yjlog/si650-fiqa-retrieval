import math


def metrics(ranking, relevant):
    if len(ranking) != len(set(ranking)):
        raise ValueError("Ranking contains duplicate IDs")
    if not relevant:
        raise ValueError("Evaluation requires at least one positive qrel per query")
    gain = sum(
        1 / math.log2(i + 2) for i, did in enumerate(ranking[:10]) if did in relevant
    )
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
    return gain / ideal, len(set(ranking[:100]) & relevant) / len(relevant)


def check_metrics():
    positive = {"a", "b"}
    assert (
        abs(metrics(["a", "x", "b"], positive)[0] - 1.5 / (1 + 1 / math.log2(3)))
        < 1e-12
    )
    assert metrics(["a", "x"], positive)[1] == 0.5
    assert metrics(["a", "b"], positive) == (1, 1)
    assert metrics([], positive) == metrics(["x"], positive) == (0, 0)
    try:
        metrics(["a", "a"], positive)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicates must not receive credit")
