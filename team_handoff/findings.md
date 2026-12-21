# Reading the experiment

## Main comparison

The main test set contains 648 questions. E5 reaches nDCG@10 of 0.37447 versus 0.24896 for BM25. The mean paired gain is 0.12551 with a 95% bootstrap interval of [0.10090, 0.14897]. Recall@100 is 0.68117 versus 0.55330. The gain is 0.12787, interval [0.09949, 0.15631]. Both intervals concern differences in mean score on this benchmark. Keep five decimal places for Random, which rounds to zero at lower precision.

On early ranking, E5 wins 304 questions, BM25 wins 115 and 229 tie. Of these ties, 185 have no labeled hit for either method in ten. For recall, the counts are 224 E5 wins, 59 BM25 wins and 365 ties. Both methods miss all positives within 100 on 73 questions. Avoid presenting the aggregate gain as a universal one.

Questions 15 and 9556 show why the two metrics are complementary. Both methods return the only labeled answer somewhere in 100 for each question. For the USPS money order, E5 moves the passage from rank 23 to 1. For pre-market trading, BM25 places it first while E5 places it 37th. Each method can therefore win early ranking while tying on recall.

## Exploratory work

- In the short group (325 questions), E5 gains 0.11712 nDCG. In the long group (323), it gains 0.13395. Both improve. These observations do not establish that length causes the difference. The threshold was the dev median of 10 words.
- Removing the specified 39 words from both sides increases dev BM25 nDCG from 0.26718 to 0.27187 and recall from 0.54474 to 0.54834. This is a small exploratory change on 500 dev questions. The test comparison retains the original BM25.
- On the recorded laptop, fresh setup took 6.59 s for BM25 and 89.23 s for E5. After ten warm-ups, mean query times were 10.71 ms and 27.86 ms, with P95 of 13.94 ms and 34.55 ms. Both returned 100 results. Timings vary with hardware and load. Batch time divided by question count would measure throughput, not interactive latency.
- The raw posting arrays occupy 56,008,200 bytes and the dense matrix 88,531,968 bytes. The comparison excludes other objects, IDs, text and model weights. These values do not describe total process memory.

## Limitations and next experiments

The reference judgments are incomplete. A top result without a judgment earns no credit even if it addresses the question. One positive test pair points to an empty passage. E5 truncates 2,446 of 57,638 passages (4.24%) and none of the 6,648 questions. The audit counts truncation but cannot establish whether it removes the answer.

Results concern one English collection, one pretrained checkpoint and one fixed lexical configuration. Pretraining overlap was not audited. Historical answers may be outdated. Ranking quality does not measure factual accuracy or suitability of financial advice.

A follow-up could test reciprocal rank fusion on dev because each retriever wins on some questions. Another could split long passages and evaluate the affected subset separately. Neither extension is part of the measured comparison.
