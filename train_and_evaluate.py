"""Train the reranker on SQuAD train articles, then test on SQuAD dev.

Dev articles are never used for training or for choosing the refusal threshold.
    python train_and_evaluate.py
"""
import json
import random
import time
import urllib.request
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from askdocs.retrieval import HybridIndex

URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/"
GROUP = 35          # articles per training index: the same size as the dev set
N_GROUPS = 6        # five to train on, one to pick the refusal threshold
Q_PER_GROUP = 2500
KEEP = 0.95         # accept at least 95% of on-topic questions


def load(name):
    path = Path("data") / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL + name, path)
    return json.loads(path.read_text(encoding="utf-8"))["data"]


def flatten(articles):
    """All paragraphs, plus (question, number of the paragraph that answers it)."""
    texts, questions = [], []
    for art in articles:
        for p in art["paragraphs"]:
            questions += [(q["question"], len(texts)) for q in p["qas"] if not q["is_impossible"]]
            texts.append(p["context"])
    return texts, questions


def run(index, questions, model=None):
    """Yield candidates, features and scores for each question."""
    for s in range(0, len(questions), 500):
        batch = questions[s:s + 500]
        q, bm25, lsa = index.score_all([x[0] for x in batch])
        for i, (text, gold) in enumerate(batch):
            cand = index.candidates(bm25[i], lsa[i])
            yield gold, cand, index.features(text, q[i], bm25[i], lsa[i], cand), bm25[i], lsa[i]


def rank_of(gold, ids, scores):
    order = ids[np.argsort(-scores, kind="stable")]
    where = np.flatnonzero(order == gold)
    return int(where[0]) + 1 if len(where) else 10**6


def summary(ranks):
    r = np.array(ranks)
    return {"hit@1": round(float((r <= 1).mean()), 4), "hit@3": round(float((r <= 3).mean()), 4),
            "hit@5": round(float((r <= 5).mean()), 4),
            "mrr@10": round(float(np.where(r <= 10, 1 / r, 0).mean()), 4)}


def top_scores(index, questions, model):
    rows = [f for _, _, f, _, _ in run(index, questions)]
    p = model.predict_proba(np.vstack(rows))[:, 1]
    ends = np.cumsum([len(r) for r in rows])[:-1]
    return np.array([s.max() for s in np.split(p, ends)])


def main():
    rng = random.Random(0)
    train = load("train-v2.0.json")
    rng.shuffle(train)
    groups = [train[i * GROUP:(i + 1) * GROUP] for i in range(N_GROUPS)]

    X, y = [], []
    for g in groups[:-1]:
        texts, qs = flatten(g)
        for gold, cand, feats, _, _ in run(HybridIndex(texts), rng.sample(qs, Q_PER_GROUP)):
            X.append(feats)
            y.append(cand == gold)
    X, y = np.vstack(X), np.concatenate(y)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                                           min_samples_leaf=100, random_state=0).fit(X, y)

    # Refusal threshold, from the sixth group only.
    texts, val_q = flatten(groups[-1])
    threshold = float(np.quantile(top_scores(HybridIndex(texts), rng.sample(val_q, Q_PER_GROUP), model), 1 - KEEP))

    # Final test on dev.
    texts, qs = flatten(load("dev-v2.0.json"))
    index = HybridIndex(texts)
    everything = np.arange(len(texts))
    ranks = {"bm25": [], "lsa": [], "hybrid + reranker": []}
    in_pool, best = [], []
    for gold, cand, feats, bm25, lsa in run(index, qs):
        p = model.predict_proba(feats)[:, 1]
        ranks["bm25"].append(rank_of(gold, everything, bm25))
        ranks["lsa"].append(rank_of(gold, everything, lsa))
        ranks["hybrid + reranker"].append(rank_of(gold, cand, p))
        in_pool.append(gold in cand)
        best.append(p.max())

    # Off-topic questions: answers live in articles that are not in the index.
    off = [q for g in groups[-1:] for q in flatten(g)[1]]
    off_scores = top_scores(index, rng.sample(off, Q_PER_GROUP), model)

    t = time.perf_counter()
    for text, _ in qs[:200]:
        index.search(text, model)
    ms = (time.perf_counter() - t) / 200 * 1000

    result = {
        "test_set": {"name": "SQuAD 2.0 dev", "paragraphs": len(texts), "answerable_questions": len(qs)},
        "training": {"questions": Q_PER_GROUP * (N_GROUPS - 1), "question_paragraph_pairs": len(y)},
        "retrieval": {name: summary(r) for name, r in ranks.items()},
        "answer_in_candidates": round(float(np.mean(in_pool)), 4),
        "refusal": {"threshold": round(threshold, 4),
                    "on_topic_accepted": round(float((np.array(best) >= threshold).mean()), 4),
                    "off_topic_refused": round(float((off_scores < threshold).mean()), 4)},
        "search_ms_per_question": round(ms, 1),
    }
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, "models/reranker.joblib")
    Path("results/metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
