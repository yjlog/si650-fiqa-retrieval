# Financial question-answering retrieval on FiQA

This SI 650 / EECS 549 project compares random sampling, BM25 and E5-small-v2 on the same 57,638 passages. Search returns existing text, IDs and ranking scores. No hosted model API, reranking, generation or FiQA training is involved.

## Test results

| Method | nDCG@10 | Recall@100 |
| --- | ---: | ---: |
| Random, 5 seeds (mean ± sample SD) | 0.00012 ± 0.00027 | 0.00240 ± 0.00205 |
| BM25, k1 = 1.2, b = 0.75 | 0.24896 | 0.55330 |
| intfloat/e5-small-v2 | **0.37447** | **0.68117** |

E5 improved mean nDCG by 0.12551 across 648 test questions. BM25 still won 115 individual comparisons. For “How does pre-market trading work?” BM25 ranked the labeled passage first, E5 ranked it 37th. Both received full recall. [See six cases](team_handoff/case_notes.md), [the test differences](final/paired_test.csv), [paired intervals](final/confidence_intervals.csv) and [limitations](team_handoff/findings.md).

![Full-corpus retrieval and evaluation](figures/png/01_pipeline.png)

## Install

From the extracted code directory or repository root, use a fresh Python 3.9 or 3.11 environment. The recorded runs used 64-bit Python 3.9.13 on Windows. Set up a virtual environment, then activate it in your shell.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux instead
# source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows or Linux install the appropriate PyTorch wheel first. For the measured NVIDIA setup use the first command. For CPU only use the second. On macOS omit both and let requirements install PyTorch.

```sh
# NVIDIA
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# CPU alternative
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

## Fast verification without encoding documents

```sh
python fetch_assets.py data
python analyze.py
python generate_figures.py
```

Only the first command needs network access. The other two verify all saved rankings and regenerate tables and figures. Expect 15 runs, 8,536 query rows and 853,600 ranked pairs. Analysis checks coverage, unique IDs, score order, lexical tie order and agreement with independently recomputed per-question metrics. No model download is needed for this path.

## Interactive search

```sh
python fetch_assets.py all
python smoke_test.py
python search.py --method bm25 --query "How does pre-market trading work?" --top-k 3
python search.py --method both --query "Can I send a money order from USPS as a business?" --top-k 5
python search.py
```

The smoke test uses 100 real passages with CPU inference in a temporary directory. BM25 needs only the dataset. The first E5 search builds a full document cache if missing. Allow extra time on CPU. In the prompt type `/bm25`, `/e5`, `/both` or `/quit`. Set `--full` for full text, `--top-k` for 1–100 hits (default 10), and `--device cpu` to force CPU. Each score belongs to its own method.

For the optional side-by-side web demo run the two commands below, then open the local URL printed by Streamlit. Select the method and number of hits, enter an English question and press Search.

```sh
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

## Full reproduction

Full runs replace the corresponding files under `final/` and `figures/`. Use a fresh copy to keep the release measurements intact.

```sh
python fetch_assets.py all
python run_experiments.py --all --rebuild --device auto
python check_search.py
```

This builds both indexes, runs dev and test with the settings in [main.json](configs/main.json), benchmarks single queries, audits token lengths, verifies every ranking and exports eight figures as PNG, PDF and SVG. Omitting `--rebuild` allows the validated device-specific document cache to be reused. Omitting `--all` skips the analysis and drawing subprocesses. The reference run on an RTX 5060 Laptop GPU recorded about 89 seconds for E5 setup. Times vary with hardware. CPU runs use float32 and can differ in close rankings from CUDA float16.

The cache under `cache/<device>/` holds document IDs, normalized vectors and build metadata. A full run also caches the benchmark question embeddings by exact normalized text to avoid differences caused by FP16 batch padding. New user questions are encoded on demand and never added to this disk cache. No judgments or saved ranks are used by the search interfaces. The latency experiment always encodes the query. After a full run `check_search.py` checks interactive top-ten IDs against the saved rankings on the same device.

## Evidence and handoff

- [Methods](team_handoff/methods.md) explains the preprocessing, custom BM25, model, split and metric conventions. [FiQA](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) and the [pinned E5 checkpoint](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52) are fetched from their providers. Keep their attribution and terms when reusing them.
- [Summary](final/summary.csv) and [per-query metrics](final/per_query.csv) use official dev and test qrels. Each compressed JSONL file in [runs](final/runs) stores a string query ID and an ordered list of [document ID, score] pairs. Rank starts at 1. Method, split and optional seed are encoded by the filename. [Run manifest](final/run.json) records the code revision, configuration, hardware and timing. The four files in `results/` preserve historical progress-check aggregates for regression checks.
- [Development ablation](final/ablation_dev.csv), [length groups](final/length_groups.csv) and [efficiency](final/efficiency.csv) are separate analyses. See [team instructions](team_handoff/START.md) for the writing and presentation material. The study notes describe the frozen release. Update the notes if you change the data, methods or measurements.
- To package this release with an offline viewer, run `python build_handoff.py ../SI650_Final_Team_Handoff` from an unmodified copy. Choose an unused output name. Open the resulting folder’s `index.html`. Figures and tables work offline.
- Code, experiments and analysis were prepared with Codex assistance. The report and presentation are separate team deliverables. Record actual authorship, verification and AI use in accordance with course instructions.

## Troubleshooting

If a file fails validation, move the affected data or model directory aside and rerun the downloader. Use `--rebuild` for a damaged vector cache. If CUDA runs out of memory, switch to CPU. A CPU-only machine need not repeat full encoding to audit the reference scores. No local paths, model weights, GitHub credentials or private API keys are required in the submission.
