# AskDocs

Upload a PDF, ask a question, and get an answer with the page it came from. If the documents don't seem to contain the answer, AskDocs says so.

## How it works

1. **Read and chunk:** text is split into 120-word passages with a 30-word overlap. Each passage keeps its page number.
2. **Find candidates:** BM25 (keyword search) and LSA (TF-IDF compressed with SVD) each suggest their 20 best passages.
3. **Rerank:** a gradient-boosted model scores every candidate on 14 signals, such as how many question words appear in one sentence, or whether a "when" question's sentence contains a date.
4. **Refuse or answer:** below a score threshold it refuses. Otherwise an LLM on Groq writes the answer from the top 4 passages. Answers that cite a passage that doesn't exist are dropped and replaced by a direct quote.

## Results

Tested on SQuAD 2.0 dev: 5,928 answerable questions over 1,204 paragraphs, from articles never used in training.

| Method | Right passage first | In top 3 | In top 5 | MRR@10 |
|---|---|---|---|---|
| LSA only | 61.6% | 80.3% | 85.8% | 0.721 |
| BM25 only | 80.2% | 91.5% | 94.0% | 0.862 |
| **Hybrid + reranker** | **83.4%** | **93.2%** | **95.0%** | **0.886** |

The refusal threshold accepts 94.6% of on-topic questions and refuses 60.6% of off-topic ones. These numbers measure retrieval, not the wording of the LLM's answers.

## Run it

Needs Python 3.12 or newer. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_and_evaluate.py      # downloads SQuAD (46 MB), trains, writes results/metrics.json
python -m pytest
uvicorn app:app --reload          # open http://127.0.0.1:8000
```

Run the training step first: a saved model should be loaded with the same scikit-learn version that made it.

Without a key the app quotes the best sentence. For written answers, set a Groq key and a model name from the Groq console before starting:

```powershell
$env:GROQ_API_KEY = "your key"
$env:GROQ_MODEL = "a model name from the Groq console"
```

With a key set, the question and the top 4 passages are sent to Groq.

## Limits

- LSA is not a neural embedding, so paraphrases that share no words with the text are often missed.
- More than a third of off-topic questions pass the threshold; the LLM prompt is the second check.
- The threshold was set on a large collection and is less reliable on very short documents.
- Scanned PDFs need OCR first. Documents are kept in memory for one user and are lost on restart.

Data: [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), CC BY-SA 4.0.
