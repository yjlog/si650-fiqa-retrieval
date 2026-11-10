# Financial Question-Answering Retrieval on FiQA

SI 650 / EECS 549 progress check. This project compares random retrieval, untuned BM25, and one fixed pretrained E5 model over the complete BEIR FiQA corpus. All methods return 100 unique original document IDs for each query. No FiQA fine-tuning or test-based tuning was performed.

| Method | Test nDCG@10 | Test Recall@100 |
| --- | ---: | ---: |
| Random, five seeds (mean ± sample SD) | 0.00012 ± 0.00027 | 0.00240 ± 0.00205 |
| BM25 (k1 = 1.2, b = 0.75) | 0.24896 | 0.55330 |
| intfloat/e5-small-v2 | 0.37447 | 0.68117 |

These are measured scores on the 648 official test queries searching 57,638 documents. Development results and individual random-seed scores are in the committed metric files. E5 improved the aggregate test scores by 0.12551 and 0.12787 respectively; no statistical significance claim is made.

## Reproduce

From this directory, use a Python environment with the dependencies in requirements.txt. The measured CUDA run used PyTorch 2.8.0+cu128 on an RTX 5060 Laptop GPU, Transformers 4.57.1, NumPy 1.26.4, and NLTK 3.9.2. Install the PyTorch build appropriate for your GPU or use the slower CPU option. The script does not require API credentials or hosted model inference.

    python -m pip install -r requirements.txt
    python fetch_assets.py all --revision ffb93f3bd4047442299a41ebb6fa998a38507c52
    python experiment.py all --device cuda --batch-size 48
    python analyze.py

For only the baselines, run the following:

    python fetch_assets.py data
    python experiment.py baselines

For CPU dense retrieval, pass the CPU device option; the encoder then runs in float32 and scores may differ slightly. The CUDA setting uses float16 encoder weights, float32 pooling and normalization, and exact full-corpus inner products in float32.

## Evidence and methods

- results/data_stats.json and results/data_manifest.json: audited counts, whitespace-token lengths, and SHA-256 hashes of the acquired [BEIR FiQA](https://github.com/beir-cellar/beir#beir-datasets) archive and its files.
- results/baseline_metrics.json: fixed parameters, five random seeds, separate development and test results, and timing.
- results/e5_metrics.json: fixed [E5 checkpoint](https://huggingface.co/intfloat/e5-small-v2), execution settings, split-level metrics, and timing.
- Each run writes a compressed ranking and a per-query CSV under results/. The analyze.py script recomputes all metrics from the saved ranks, verifies complete split coverage and unique IDs, and writes case analysis locally.

FiQA positives come from the official qrels. Unjudged documents receive zero credit; their relevance is unverified. We preserve original document IDs, including empty texts. BM25 uses case-folded alphanumeric tokens, Porter stemming, and no stopword removal. E5 uses the model's query and passage prefixes, 512-token truncation, attention-mask mean pooling, and L2 normalization. Ties are resolved by ascending string document ID. Dataset files, model weights, and per-query run files are downloaded or generated locally.
