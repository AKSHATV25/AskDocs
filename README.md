# AskDocs

Upload a PDF, ask a question, and get an answer with the page it came from. If the documents don't seem to contain the answer, AskDocs says so.

![AskDocs answering four questions about a sample handbook with page citations, then refusing one the handbook does not cover](docs/demo.gif)

The demo is sped up 1.5x and uses a made-up handbook. [Full-speed video](docs/demo.mp4).

## How it works

1. **Read and chunk:** text is split into 120-word passages with a 30-word overlap. Each passage keeps its page number.
2. **Find candidates:** BM25 (keyword search), LSA (TF-IDF compressed with SVD) and sentence embeddings searched with FAISS each suggest their 20 best passages.
3. **Rerank:** a gradient-boosted model scores every candidate on 16 signals, such as how many question words appear in one sentence, or whether a "when" question's sentence contains a date.
4. **Refuse or answer:** below a score threshold it refuses. Otherwise an LLM on Groq writes the answer from the top 4 passages. If the documents add up to 8 passages or fewer, such as a resume, the LLM reads all of them and decides for itself. Answers that cite a passage that doesn't exist are dropped and replaced by a direct quote.

## Results

Tested on SQuAD 2.0 dev: 5,928 answerable questions over 1,204 paragraphs, from articles never used in training. Both versions were trained and tested on the same questions; the only difference is the embedding search.

| Measure | Before (BM25 + LSA) | After (+ embeddings, FAISS) | Change |
|---|---|---|---|
| **Right passage first** | 83.5% | **85.2%** | +1.6 points |
| Right passage in top 3 | 93.1% | 94.4% | +1.3 points |
| Right passage in top 5 | 95.1% | 96.2% | +1.0 points |
| **Right passage first, reworded questions** | 35.1% | **41.8%** | +6.6 points |
| On-topic questions accepted | 94.4% | 94.2% | -0.3 points |
| Off-topic questions refused | 59.7% | 62.1% | +2.4 points |
| MRR@10 | 0.886 | 0.900 | +0.014 |
| Search time per question (laptop CPU) | 15.6 ms | 32.0 ms | +16.4 ms |

Changes are calculated before rounding. *Reworded questions* are the 515 that share under half their words with the right passage. Embeddings help most there, at the cost of about twice the search time. Overall they fixed 193 questions and broke 96. These numbers measure retrieval, not the wording of the LLM's answers.

The embedding model is `msmarco-MiniLM-L6-cos-v5`. The more common `all-MiniLM-L6-v2` was trained on SQuAD, which also trains the reranker here, so the reranker would learn to trust it too much.

## Run it

Needs Python 3.12 or newer. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_and_evaluate.py      # downloads SQuAD (46 MB) and the embedding model, trains, compares before and after
python -m pytest
uvicorn app:app --reload          # open http://127.0.0.1:8000
```

Run the training step first: a saved model should be loaded with the same scikit-learn version that made it.

Without a key the app quotes the best sentence. For written answers, set a Groq key and a model name from the Groq console before starting:

```powershell
$env:GROQ_API_KEY = "your key"
$env:GROQ_MODEL = "a model name from the Groq console"
```

With a key set, the question and the top 4 passages are sent to Groq (all passages if there are 8 or fewer).

If Windows Smart App Control blocks a package file ("An Application Control policy has blocked this file"), installing a slightly older release of that package can help.

## Limits

- FAISS runs an exact search here. It is fast enough for thousands of passages; millions would need an approximate index.
- More than half of reworded questions still do not get the right passage first.
- More than a third of off-topic questions pass the threshold; the LLM prompt is the second check.
- The threshold was set on a large collection and is less reliable on very short documents.
- Scanned PDFs need OCR first. Documents are kept in memory for one user and are lost on restart.

Data: [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), CC BY-SA 4.0.
