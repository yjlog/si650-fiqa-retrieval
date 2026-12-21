# Methods and data notes

Use the values in `final/summary.csv` for the results table. In the handoff ZIP they are in `03_Results/summary.csv`. All scores use the 0–1 scale. The research task ranks existing financial passages. It does not generate or certify an answer.

## What went into the index

- The [BEIR FiQA archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) provides 57,638 passages and 6,648 questions. Split membership comes from the official judgments. Train has 5,500 questions and 14,166 positive pairs, dev has 500 and 1,238, test has 648 and 1,706. No model uses train labels.
- Use original IDs as strings. Join title and body, collapse whitespace and sort by string ID. All titles were empty. Retain the 38 empty passages and the 39 duplicate-text records beyond the first occurrence, which include repeats of empty text. The official labels include 35, 2 and 1 positive pairs pointing to empty documents in train, dev and test respectively.
- The progress-check text pipeline was retained for comparability. It keeps URLs and HTML entities and does not strip markup. BM25 keeps stopwords in the main comparison. These details differ from the earlier proposal. Word counts split on whitespace. The 512-token limit instead uses E5 tokenization, including prefix and special tokens.
- The data examples file uses actual question IDs 594, 620 and 753 with the first positive by string ID. Examples are excerpts of historical user posts.

## How each system ranks

1. Random draws 100 distinct document IDs uniformly without replacement from the full corpus per question. A Python Random generator restarts for each split and seed (13, 23, 37, 53, 71). Synthetic scores 100 to 1 preserve sampled order. Compute each seed’s average first, then report the five-seed mean and sample standard deviation.
2. BM25 case-folds, extracts alphanumeric runs, then applies NLTK Porter stemming to queries and passages. For example, 401(k) yields 401 and k. It builds inverted lists with precomputed document weights. For each query term multiply its count by log(1 + (N − df + 0.5)/(df + 0.5)) and tf × (k1 + 1) / [tf + k1 × (1 − b + b × length / average length)]. Sum across terms. Fixed k1 = 1.2 and b = 0.75 match the progress check. This is a custom BM25 implementation.
3. [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52) receives “query: ” or “passage: ” followed by the normalized text, with no stemming. It truncates at 512 tokens. Sort by text length to reduce padding in batches of 48, then restore original order. Average non-padding hidden states, normalize to unit length and compute exact dot products against all 57,638 vectors, in blocks of 32 questions. One 384-dimensional vector represents each document. GPU encoding uses float16, pooling and scoring use float32. No approximate index or FiQA fine-tuning.
4. Retrieve 100 distinct IDs per question. For score ties use ascending string ID. Neither a random rank score nor an E5 cosine value measures confidence.

## How to interpret the numbers

With binary relevance, DCG sums 1/log2(rank + 1) for positives within ten. Divide by the ideal DCG for up to ten known positives. Recall divides the number of positives in the first 100 by the total known positives for that question. Average questions equally. Unjudged passages earn zero credit and may still answer a question.

The test split was evaluated previously during the progress check. We repeated that same setting without using test results to tune it. The additional BM25 run filters 39 specified words before stemming in both queries and documents on dev only. It keeps negation such as “not”. The dev median of 10 whitespace words divides short (≤10) and long (>10) test questions.

Resample 648 paired question differences with replacement 2,000 times using NumPy seed 650. Take percentiles 2.5 and 97.5 of the mean differences. These intervals reflect query sampling, not retraining variability. Count differences within ±1e−12 as ties. The benchmark is one machine, CPU BM25 versus GPU E5 plus CPU sorting. Setup includes model loading and document encoding for a fresh E5 build. Latency includes query encoding, scoring and ranking, using the first 10 dev questions as warm-up and the next 100 in string-ID order. Index bytes count posting arrays or the embedding matrix only. Python overhead and model weights are excluded.
