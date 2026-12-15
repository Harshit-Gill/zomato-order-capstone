"""Retrieval over the help-centre corpus (Part D tasks 2 and 3).

Every document is indexed as the string "<doc_id>: <text>", because customers
quote policy identifiers and the identifier is part of what they search for.

Dense embeddings: the brief's free path is a sentence-embedding model
(all-MiniLM-L6-v2). huggingface.co is blocked where this project was built, so
the documented stand-in is used: TF-IDF vectors (L2-normalised, so cosine
similarity = dot product) fitted on the 18 indexed strings. It is labelled
"dense (TF-IDF stand-in)" everywhere. If sentence-transformers can load the
model (USE_SENTENCE_TRANSFORMERS=1), it is used instead with the same interface.
"""
import json
import os
import re
from functools import lru_cache

import numpy as np

CORPUS_PATH = "data/help_center.json"
CHROMA_DIR = "chroma_store"
COLLECTION = "help_center"
RRF_K = 60
TOP_K = 10


def bm25_tokens(text: str) -> list:
    """Split on anything that is not a letter or digit: 'ZPOL-GC-04' -> ['zpol', 'gc', '04']."""
    return re.findall(r"[a-z0-9]+", text.lower())


@lru_cache(maxsize=1)
def load_corpus():
    """Return (doc_ids, indexed strings '<doc_id>: <text>', raw texts)."""
    docs = json.load(open(CORPUS_PATH, encoding="utf-8"))
    ids = [d["doc_id"] for d in docs]
    return ids, [f"{d['doc_id']}: {d['text']}" for d in docs], [d["text"] for d in docs]


def category_of(doc_id: str) -> str:
    """The two letters after 'ZPOL-': ZPOL-RF-01 -> 'RF'."""
    return doc_id.split("-")[1]


def recursive_split(text: str, chunk_size: int = 300, separators=("\n\n", "\n", ". ", " ", "")) -> list:
    """A short recursive character splitter: keep the text whole if it fits, otherwise
    split on the first separator that occurs and recurse on pieces that are still too long."""
    if len(text) <= chunk_size:
        return [text]
    sep = next((s for s in separators if s and s in text), "")
    if not sep:
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    chunks, current = [], ""
    for piece in text.split(sep):
        candidate = piece if not current else current + sep + piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return [c for chunk in chunks for c in recursive_split(chunk, chunk_size, separators)]


# ----------------------------------------------------------------------------
# Embeddings
# ----------------------------------------------------------------------------
class Embedder:
    """Unit-length document/query vectors from ONE model (TF-IDF stand-in or MiniLM)."""

    def __init__(self):
        _, docs, _ = load_corpus()
        self.kind = "tfidf"
        if os.environ.get("USE_SENTENCE_TRANSFORMERS") == "1":
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
                self.kind = "minilm"
            except Exception:
                self.kind = "tfidf"
        if self.kind == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.model = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True, norm="l2",
                                         stop_words="english").fit(docs)  # drop function words

    @property
    def label(self) -> str:
        return "dense (TF-IDF stand-in)" if self.kind == "tfidf" else "dense (all-MiniLM-L6-v2)"

    def encode(self, texts: list) -> np.ndarray:
        if self.kind == "minilm":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float64)
        return self.model.transform(texts).toarray()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


# ----------------------------------------------------------------------------
# Chroma collection (cosine distance)
# ----------------------------------------------------------------------------
def build_index():
    """(Re)create the persisted Chroma collection; returns the collection."""
    import chromadb
    ids, docs, _ = load_corpus()
    vectors = get_embedder().encode(docs)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    col.add(ids=ids, documents=docs, embeddings=vectors.tolist(),
            metadatas=[{"category": category_of(i)} for i in ids])
    return col


@lru_cache(maxsize=1)
def get_collection():
    import chromadb
    return chromadb.PersistentClient(path=CHROMA_DIR).get_collection(COLLECTION, embedding_function=None)


# ----------------------------------------------------------------------------
# The four retrievers. Each returns a list of (doc_id, score), best first.
# ----------------------------------------------------------------------------
def dense_search(query: str, k: int = TOP_K, where: dict | None = None) -> list:
    """Cosine similarity through Chroma: similarity = 1 - cosine distance.
    A query that shares no vocabulary with the corpus has a zero vector, so no
    similarity can be computed: it returns no documents (top similarity 0)."""
    q = get_embedder().encode([query])[0]
    if np.linalg.norm(q) == 0:
        return []
    res = get_collection().query(query_embeddings=[q.tolist()], n_results=k, where=where)
    return [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


@lru_cache(maxsize=1)
def _bm25():
    from rank_bm25 import BM25Okapi
    ids, docs, _ = load_corpus()
    return ids, BM25Okapi([bm25_tokens(d) for d in docs])


def bm25_search(query: str, k: int = TOP_K) -> list:
    """BM25 (term frequency, inverse document frequency, length normalisation);
    only documents with a positive score are returned."""
    ids, bm25 = _bm25()
    scores = bm25.get_scores(bm25_tokens(query))
    order = sorted(range(len(ids)), key=lambda j: (-scores[j], j))
    return [(ids[j], float(scores[j])) for j in order if scores[j] > 0][:k]


def hybrid_search(query: str, k: int = TOP_K) -> list:
    """Reciprocal rank fusion of the dense and BM25 top 10: score = 1/(60 + rank_dense) + 1/(60 + rank_bm25)."""
    fused = {}
    for ranking in (dense_search(query, TOP_K), bm25_search(query, TOP_K)):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:k]


@lru_cache(maxsize=1)
def _cross_encoder():
    """Load a cross-encoder if one can be downloaded and run; otherwise None."""
    if os.environ.get("USE_CROSS_ENCODER") != "1":
        return None
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception:
        return None


def cross_encoder_available() -> bool:
    return _cross_encoder() is not None


def reranked_search(query: str, k: int = TOP_K) -> list:
    """Hybrid top 10 re-ordered by a cross-encoder. With no cross-encoder available
    the hybrid order is returned unchanged (row d = row c, as the brief allows)."""
    hits = hybrid_search(query, TOP_K)
    ce = _cross_encoder()
    if ce is None or not hits:
        return hits[:k]
    ids, docs, _ = load_corpus()
    text_of = dict(zip(ids, docs))
    scores = ce.predict([(query, text_of[d]) for d, _ in hits])
    return sorted(zip([d for d, _ in hits], map(float, scores)), key=lambda t: -t[1])[:k]


RETRIEVERS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "rerank": reranked_search}
