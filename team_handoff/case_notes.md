# Six examples for discussion

Every rank refers to the same labeled passage across methods. The excerpts and top ten ID lists can be traced through cases.csv and case_passages.csv. Interpretations are hypotheses. A missing label does not establish irrelevance.

| Query and need | Evidence from retrieved passages | What it illustrates |
|---|---|---|
| 15 — Can a business send a USPS money order? | Positive 325273 mentions a “business name and address” in the “From section”. It rises from BM25 rank 23 to E5 rank 1. BM25 ranks 230003 first, an unjudged passage comparing USPS and FedEx shipping costs. | The carrier name may draw lexical search toward shipping. Both methods recover the positive within 100, only E5 places it in the first ten. |
| 1074 — How common is “pass-through” health insurance? | Positive 443960 names a “self-funded plan”. E5 ranks it first. BM25 misses it in 100 and ranks 544869 first, a broad opinion about health insurance. | The passage translates informal wording into insurance terminology. The positive also contains “pass-through”, so the example alone cannot prove a synonym mechanism. |
| 9556 — How does pre-market trading work? | Positive 37040 discusses brokers allowing “pre-market and post-market” trades. BM25 puts it first and E5 puts it 37th. E5’s unjudged first hit 236133 describes a limit order on a thinly traded stock. | A narrow trading-session term matters. Both methods have full recall but only BM25 earns top-ten credit. Pair this slide with query 15. |
| 1469 — Why report EBITDA alongside net profit? | Positive 444589 starts with EBITDA. BM25 places it first and E5 eighth. E5’s unjudged first hit 312984 discusses reporting tools and net versus gross sales. | General accounting vocabulary can distract from a specific financial measure. E5 still earns partial discounted gain. |
| 3932 — How do low rates affect house prices? | Neither system retrieves a positive in ten. E5 finds 107697 at rank 15, covering one of two positives. Both miss 527443, which explicitly discusses cheaper borrowing, in their first 100. | A zero nDCG@10 can coexist with Recall@100 of 0.5. Coverage and early ranking answer different questions. |
| 6080 — Is ScholarShare a legitimate 529 plan? | Both rank 22856 first and miss 164513 in the first 100. The former discusses state plans and fees. The latter explicitly addresses company validity. | One visible hit can hide an omitted part of the information need. Both earn 0.5 recall and about 0.613 nDCG. |

## Selection and boundaries

The 20 examples include five largest changes in either direction, five random double-zero cases and five from the full test set. Ties use the existing question order. Sampling uses Python seed 549. The six examples above were selected for explanation, not to estimate how often a pattern occurs. Use the full test table to describe prevalence. Document excerpts are cut for display at 450 characters and may omit later details. A displayed excerpt ending early is not evidence of model truncation.
