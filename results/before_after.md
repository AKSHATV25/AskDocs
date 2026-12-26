| Measure | Before (BM25 + LSA) | After (+ embeddings, FAISS) | Change |
|---|---|---|---|
| Right passage first | 83.5% | 85.2% | +1.6 points |
| Right passage in top 3 | 93.1% | 94.4% | +1.3 points |
| Right passage in top 5 | 95.1% | 96.2% | +1.0 points |
| Right passage first, reworded questions | 35.1% | 41.8% | +6.6 points |
| On-topic questions accepted | 94.4% | 94.2% | -0.3 points |
| Off-topic questions refused | 59.7% | 62.1% | +2.4 points |
| MRR@10 | 0.886 | 0.900 | +0.014 |
| Search time per question | 15.6 ms | 32.0 ms | +16.4 ms |

5,928 test questions. Embeddings fixed 193 that were wrong before and broke 96 that were right.
Reworded questions: the 515 that share under half their words with the right passage.
