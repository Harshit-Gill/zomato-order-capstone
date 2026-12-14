"""Part D task 2: (re)build the persisted Chroma collection of help-centre policies.

Run from the repository root (one command rebuilds chroma_store/, which is gitignored):
    PYTHONPATH=. python scripts/partD_build_index.py
"""
import numpy as np

from app.retrieval import build_index, dense_search, get_embedder, load_corpus, recursive_split
from src.report_utils import write_auto_section

REPORT = "reports/partD_support_assistant.md"
ids, docs, texts = load_corpus()
emb = get_embedder()
vectors = emb.encode(docs)

# Index assertions: one fixed dimension, every vector unit length.
dim = vectors.shape[1]
norms = np.linalg.norm(vectors, axis=1)
assert vectors.shape == (len(docs), dim)
assert np.all(np.abs(norms - 1) < 1e-6), "a document vector is not unit length"
print(f"Embedder: {emb.label} | vectors {vectors.shape} | all unit length (max |norm-1| = {np.abs(norms - 1).max():.1e})")

# Chunking check: recursive splitter with chunk size 300.
max_text, max_indexed = max(map(len, texts)), max(map(len, docs))
chunks_text = [len(recursive_split(t, 300)) for t in texts]
chunks_indexed = [len(recursive_split(d, 300)) for d in docs]
assert all(c == 1 for c in chunks_text + chunks_indexed)
print(f"Longest policy text {max_text} chars; longest indexed string {max_indexed} chars; "
      f"chunk size 300 -> {sum(chunks_indexed)} chunks for {len(docs)} documents")

col = build_index()
count = col.count()
print(f"Chroma collection '{col.name}' (metadata {col.metadata}) holds {count} documents")
filtered = dense_search("how long does my refund take", k=5, where={"category": "RF"})
print("Metadata-filtered query (category = RF): " + ", ".join(f"{d} {s:.4f}" for d, s in filtered))

write_auto_section(REPORT, "index", "\n\n".join([
    f"- Embedder: **{emb.label}**; vector dimension **{dim}** (the TF-IDF vocabulary size); asserted that every "
    f"vector has that dimension and unit length (max |norm - 1| = {np.abs(norms - 1).max():.1e}).",
    f"- Longest document: **{max_text}** characters for the policy text alone, **{max_indexed}** characters for the "
    f"indexed string `<doc_id>: <text>`.",
    f"- Recursive character splitter, chunk size 300: {sum(chunks_text)} chunks from the texts alone and "
    f"{sum(chunks_indexed)} chunks from the indexed strings, i.e. one chunk per document either way.",
    f"- Chroma: persisted at `chroma_store/`, collection `{col.name}`, metadata `{col.metadata}` (cosine distance; "
    f"similarity = 1 - distance), each document with metadata `{{\"category\": <two letters after ZPOL->}}`.",
    f"- **Collection count: {count}**",
    "- Metadata-filtered query `\"how long does my refund take\"` with `where={\"category\": \"RF\"}`:",
    "| rank | doc_id | cosine similarity |\n|---|---|---|\n"
    + "\n".join(f"| {r} | {d} | {s:.4f} |" for r, (d, s) in enumerate(filtered, 1)),
]))
