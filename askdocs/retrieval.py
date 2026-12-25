"""Two-stage retrieval: BM25 + LSA find candidates, a trained model reranks them."""
import re

import numpy as np
import snowballstemmer
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (ENGLISH_STOP_WORDS, CountVectorizer,
                                             TfidfTransformer, TfidfVectorizer)
from sklearn.preprocessing import normalize

_stemmer = snowballstemmer.stemmer("english")
_cache: dict[str, str] = {}

FEATURES = ["bm25", "bm25_vs_best", "lsa", "lsa_vs_best", "coverage",
            "rarest_term_found", "bigram_overlap", "log_length",
            "sentence_coverage", "sentence_coverage_top2", "sentence_vs_best",
            "sentence_answer_type", "chunk_answer_type", "char_ngram_sim"]

MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
ANSWER_TYPES = [  # what the answer should look like, guessed from the question
    (re.compile(r"\b(when|what (year|date|day|month|century|decade))\b", re.I),
     re.compile(rf"\b(1\d{{3}}|20\d{{2}}|\d+(st|nd|rd|th) century|{MONTHS})\b")),
    (re.compile(r"\b(how (many|much|long|far|old|large|big|tall|often)|what (percent|percentage|number))\b", re.I),
     re.compile(r"\d|\b(two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)\b", re.I)),
    (re.compile(r"\b(who|whom|whose|where|what (city|country|state|person|company))\b", re.I),
     re.compile(r"(?<=[a-z,] )[A-Z][a-z]+")),
]


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\s*[•●▪]\s*|\n+", text) if s.strip()] or [text]


def answer_pattern(question: str):
    for asks, looks_like in ANSWER_TYPES:
        if asks.search(question):
            return looks_like
    return None


def tokenize(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in ENGLISH_STOP_WORDS:
            continue
        if w not in _cache:
            _cache[w] = _stemmer.stemWord(w)
        out.append(_cache[w])
    return out


class HybridIndex:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75, dims: int = 200):
        if not texts:
            raise ValueError("Cannot index an empty document")
        self.texts = texts
        self.vec = CountVectorizer(analyzer=tokenize)
        counts = self.vec.fit_transform(texts).tocsr().astype(np.float64)
        n_docs, n_terms = counts.shape
        self.length = np.asarray(counts.sum(axis=1)).ravel()

        # BM25: pre-compute every term's weight in every chunk.
        df = np.bincount(counts.indices, minlength=n_terms)
        self.idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(n_docs), np.diff(counts.indptr))
        tf = counts.data
        norm = k1 * (1 - b + b * self.length[rows] / max(self.length.mean(), 1e-9))
        weights = self.idf[counts.indices] * tf * (k1 + 1) / (tf + norm)
        self.bm25_matrix = sparse.csr_matrix((weights, counts.indices, counts.indptr), counts.shape)
        self.present = (counts > 0).astype(np.float64).tocsr()

        # LSA: compress TF-IDF into a small dense vector per chunk.
        self.tfidf = TfidfTransformer(sublinear_tf=True)
        x = self.tfidf.fit_transform(counts)
        k = min(dims, min(x.shape) - 1)
        self.svd = TruncatedSVD(k, random_state=0).fit(x) if k >= 2 else None
        self.dense = normalize(self.svd.transform(x)) if self.svd else None

        # Used only by the reranker.
        self.bigrams = [set(zip(t, t[1:])) for t in map(tokenize, texts)]
        self.sentences = [split_sentences(t) for t in texts]
        self.sentence_terms = [[set(tokenize(s)) for s in ss] for ss in self.sentences]
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 4), sublinear_tf=True)
        self.char_matrix = self.char_vec.fit_transform(texts)

    def sentence_scores(self, question: str, chunk: int) -> np.ndarray:
        """Share of the question's (idf-weighted) words found in each sentence."""
        weights = {}
        for t in set(tokenize(question)):
            col = self.vec.vocabulary_.get(t)
            weights[t] = self.idf.max() if col is None else self.idf[col]
        total = max(sum(weights.values()), 1e-9)
        return np.array([sum(w for t, w in weights.items() if t in s) / total
                         for s in self.sentence_terms[chunk]])

    def score_all(self, questions: list[str]):
        q = self.vec.transform(questions).astype(np.float64).tocsr()
        q.data[:] = 1.0
        bm25 = (q @ self.bm25_matrix.T).toarray()
        if self.svd is None:
            return q, bm25, np.zeros_like(bm25)
        dense_q = normalize(self.svd.transform(self.tfidf.transform(q)))
        return q, bm25, dense_q @ self.dense.T

    def candidates(self, bm25_row, lsa_row, depth: int = 20) -> np.ndarray:
        """Union of the best `depth` chunks from each retriever."""
        a = np.argsort(-bm25_row, kind="stable")[:depth]
        b = np.argsort(-lsa_row, kind="stable")[:depth]
        return np.unique(np.concatenate([a, b]))

    def features(self, question: str, q_row, bm25_row, lsa_row, cand) -> np.ndarray:
        """One row of FEATURES per candidate chunk."""
        q_tokens = tokenize(question)
        terms = q_row.indices
        # A word that appears in no chunk still counts against coverage.
        unseen = len(set(q_tokens)) - len(terms)
        total = self.idf[terms].sum() + unseen * self.idf.max()
        hit = self.present[cand][:, terms].toarray() if len(terms) else np.zeros((len(cand), 0))
        coverage = hit @ self.idf[terms] / max(total, 1e-9)
        rarest = hit[:, np.argmax(self.idf[terms])] if len(terms) else np.zeros(len(cand))
        q_bi = set(zip(q_tokens, q_tokens[1:]))
        bigram = np.array([len(q_bi & self.bigrams[c]) / max(len(q_bi), 1) for c in cand])
        bm, ls = bm25_row[cand], lsa_row[cand]

        looks_like = answer_pattern(question)
        sent = np.zeros((len(cand), 4))
        for i, c in enumerate(cand):
            cov = self.sentence_scores(question, c)
            best = np.argsort(-cov, kind="stable")[:2]
            sent[i, 0] = cov[best[0]]
            sent[i, 1] = cov[best].mean()
            if looks_like is None:
                sent[i, 2:] = np.nan
            else:
                sent[i, 2] = bool(looks_like.search(self.sentences[c][best[0]]))
                sent[i, 3] = bool(looks_like.search(self.texts[c]))
        char = (self.char_matrix[cand] @ self.char_vec.transform([question]).T).toarray().ravel()
        return np.column_stack([bm, bm / max(bm25_row.max(), 1e-9), ls, ls - lsa_row.max(),
                                coverage, rarest, bigram, np.log1p(self.length[cand]),
                                sent[:, 0], sent[:, 1], sent[:, 0] - sent[:, 0].max(),
                                sent[:, 2], sent[:, 3], char])

    def search(self, question: str, model=None, k: int = 4) -> list[tuple[int, float]]:
        """Return (chunk number, score). With a model the score is a probability."""
        q, bm25, lsa = self.score_all([question])
        if bm25[0].max() <= 0:      # no word of the question is in the documents
            return []
        cand = self.candidates(bm25[0], lsa[0])
        if model is None:
            scores = bm25[0][cand]
        else:
            scores = model.predict_proba(self.features(question, q[0], bm25[0], lsa[0], cand))[:, 1]
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(cand[i]), float(scores[i])) for i in order]
