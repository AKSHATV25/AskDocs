"""Train the reranker twice, without and with embeddings, and compare on SQuAD dev.

Both versions get the same training questions, the same test questions and the same
model settings. The only difference is the embedding search and its two features.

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

from askdocs.embeddings import MODEL_NAME, Encoder
from askdocs.retrieval import HybridIndex, tokenize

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


def run(index, questions):
    """Yield the right chunk, candidates, features and retriever scores for each question."""
    for s in range(0, len(questions), 500):
        batch = questions[s:s + 500]
        q, scores = index.score_all([x[0] for x in batch])
        for i, (text, gold) in enumerate(batch):
            rows = [m[i] for m in scores]
            cand = index.candidates(rows)
            yield gold, cand, index.features(text, q[i], rows, cand), rows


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
    rows = [f for _, _, f, _ in run(index, questions)]
    p = model.predict_proba(np.vstack(rows))[:, 1]
    ends = np.cumsum([len(r) for r in rows])[:-1]
    return np.array([s.max() for s in np.split(p, ends)])


def word_overlap(question, paragraph):
    """Share of the question's words that also appear in the paragraph that answers it."""
    q = set(tokenize(question))
    return len(q & set(tokenize(paragraph))) / len(q) if q else 0.0


def train_and_test(encoder, train_sets, val_set, test_set, off_topic):
    X, y = [], []
    for n, (texts, qs) in enumerate(train_sets, start=1):
        print(f"  training group {n}/{len(train_sets)}", flush=True)
        for gold, cand, feats, _ in run(HybridIndex(texts, encoder), qs):
            X.append(feats)
            y.append(cand == gold)
    X, y = np.vstack(X), np.concatenate(y)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                                           min_samples_leaf=100, random_state=0).fit(X, y)

    # Refusal threshold, from the validation group only.
    threshold = float(np.quantile(top_scores(HybridIndex(val_set[0], encoder), val_set[1], model), 1 - KEEP))

    print("  testing", flush=True)
    texts, qs = test_set
    index = HybridIndex(texts, encoder)
    everything = np.arange(len(texts))
    ranks = {name: [] for name in ["bm25", "lsa", "embeddings"][:3 if encoder else 2] + ["reranked"]}
    in_pool, best = [], []
    for gold, cand, feats, rows in run(index, qs):
        for name, row in zip(ranks, rows):
            ranks[name].append(rank_of(gold, everything, row))
        p = model.predict_proba(feats)[:, 1]
        ranks["reranked"].append(rank_of(gold, cand, p))
        in_pool.append(gold in cand)
        best.append(p.max())
    off_scores = top_scores(index, off_topic, model)

    t = time.perf_counter()
    for text, _ in qs[:200]:
        index.search(text, model)
    ms = (time.perf_counter() - t) / 200 * 1000

    metrics = {
        "retrieval": {name: summary(r) for name, r in ranks.items()},
        "answer_in_candidates": round(float(np.mean(in_pool)), 4),
        "refusal": {"threshold": round(threshold, 4),
                    "on_topic_accepted": round(float((np.array(best) >= threshold).mean()), 4),
                    "off_topic_refused": round(float((off_scores < threshold).mean()), 4)},
        "search_ms_per_question": round(ms, 1),
    }
    return {"model": model, "threshold": threshold}, metrics, np.array(ranks["reranked"])


def comparison_table(result):
    b, a = result["before"], result["after"]
    pct = [("Right passage first", lambda m: m["retrieval"]["reranked"]["hit@1"]),
           ("Right passage in top 3", lambda m: m["retrieval"]["reranked"]["hit@3"]),
           ("Right passage in top 5", lambda m: m["retrieval"]["reranked"]["hit@5"]),
           ("Right passage first, reworded questions", lambda m: m["reworded_questions"]["hit@1"]),
           ("On-topic questions accepted", lambda m: m["refusal"]["on_topic_accepted"]),
           ("Off-topic questions refused", lambda m: m["refusal"]["off_topic_refused"])]
    lines = ["| Measure | Before (BM25 + LSA) | After (+ embeddings, FAISS) | Change |", "|---|---|---|---|"]
    lines += [f"| {name} | {f(b):.1%} | {f(a):.1%} | {round((f(a) - f(b)) * 100, 1) + 0.0:+.1f} points |" for name, f in pct]
    mb, ma = (m["retrieval"]["reranked"]["mrr@10"] for m in (b, a))
    tb, ta = b["search_ms_per_question"], a["search_ms_per_question"]
    lines += [f"| MRR@10 | {mb:.3f} | {ma:.3f} | {ma - mb:+.3f} |",
              f"| Search time per question | {tb} ms | {ta} ms | {ta - tb:+.1f} ms |"]
    p = result["paired"]
    return "\n".join(lines) + (
        f"\n\n{result['test_set']['answerable_questions']:,} test questions. Embeddings fixed {p['fixed']} "
        f"that were wrong before and broke {p['broken']} that were right.\nReworded questions: the "
        f"{b['reworded_questions']['count']} that share under half their words with the right passage.\n")


def main():
    rng = random.Random(0)
    train = load("train-v2.0.json")
    rng.shuffle(train)
    groups = [flatten(train[i * GROUP:(i + 1) * GROUP]) for i in range(N_GROUPS)]
    # Draw every sample once, so both versions see identical questions.
    sets = [(texts, rng.sample(qs, Q_PER_GROUP)) for texts, qs in groups]
    off_topic = rng.sample(groups[-1][1], Q_PER_GROUP)   # answers are not in the test index
    test_set = flatten(load("dev-v2.0.json"))
    texts, qs = test_set
    reworded = np.array([word_overlap(q, texts[gold]) < 0.5 for q, gold in qs])

    print("Loading the embedding model (downloaded on the first run)", flush=True)
    encoder = Encoder()
    result = {"test_set": {"name": "SQuAD 2.0 dev", "paragraphs": len(texts), "answerable_questions": len(qs)},
              "training_questions": Q_PER_GROUP * (N_GROUPS - 1), "embedding_model": MODEL_NAME}
    ranks = {}
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    for name, enc, file in [("before", None, "reranker_before.joblib"), ("after", encoder, "reranker.joblib")]:
        print(f"{name.capitalize()}: {'with' if enc else 'without'} embeddings", flush=True)
        bundle, metrics, ranks[name] = train_and_test(enc, sets[:-1], sets[-1], test_set, off_topic)
        metrics["reworded_questions"] = {"count": int(reworded.sum()), **summary(ranks[name][reworded])}
        result[name] = metrics
        joblib.dump({**bundle, "encoder": MODEL_NAME if enc else None}, Path("models") / file)
    right_b, right_a = ranks["before"] == 1, ranks["after"] == 1
    result["paired"] = {"fixed": int((right_a & ~right_b).sum()), "broken": int((right_b & ~right_a).sum())}

    table = comparison_table(result)
    Path("results/metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    Path("results/before_after.md").write_text(table, encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
