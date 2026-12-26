"""Sentence embeddings, plus a FAISS index to search them."""
import faiss
import numpy as np

# Trained on MS MARCO search queries only. Many popular models (all-MiniLM-L6-v2 for
# one) were trained on SQuAD, which this project also uses to train its reranker.
MODEL_NAME = "sentence-transformers/msmarco-MiniLM-L6-cos-v5"


class Encoder:
    """Turns texts into unit-length vectors, so an inner product is a cosine similarity."""

    def __init__(self, name: str = MODEL_NAME):
        from sentence_transformers import SentenceTransformer  # slow import, only when needed
        self.model = SentenceTransformer(name, device="cpu")

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=len(texts) > 1000)


class VectorIndex:
    """Exact cosine search. IndexFlatIP compares against every vector, which is fast
    enough for thousands of chunks and never misses a neighbour."""

    def __init__(self, texts: list[str], encoder):
        self.encoder = encoder
        vectors = np.ascontiguousarray(encoder(texts), dtype=np.float32)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def scores(self, questions: list[str]) -> np.ndarray:
        """Similarity of every question (row) to every chunk (column)."""
        q = np.ascontiguousarray(self.encoder(questions), dtype=np.float32)
        sims, ids = self.index.search(q, self.index.ntotal)
        out = np.empty_like(sims)
        np.put_along_axis(out, ids, sims, axis=1)   # FAISS returns best-first; put back in chunk order
        return out.astype(np.float64)
