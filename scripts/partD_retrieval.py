"""Part D task 3: compare four retrievers on the 16 golden questions.

Run from the repository root (after scripts/partD_build_index.py):
    PYTHONPATH=. python scripts/partD_retrieval.py
"""
import json

import pandas as pd

from app.retrieval import RETRIEVERS, cross_encoder_available, get_embedder
from src.report_utils import md_table, write_auto_section

REPORT = "reports/partD_support_assistant.md"
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
names = {"dense": get_embedder().label, "bm25": "BM25", "hybrid": "hybrid (RRF, k=60)",
         "rerank": "hybrid + cross-encoder" if cross_encoder_available() else "hybrid + cross-encoder (unavailable: = hybrid)"}

rows, ranks = [], {r: [] for r in RETRIEVERS}
for n, g in enumerate(golden, 1):
    row = {"#": n, "question": g["question"], "expected": g["expected_doc_id"]}
    for r, fn in RETRIEVERS.items():
        ids = [d for d, _ in fn(g["question"])][:10]
        rank = ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None
        ranks[r].append(rank)
        row[names[r]] = rank if rank else "miss"
    rows.append(row)
rank_df = pd.DataFrame(rows)

summary = pd.DataFrame([{"retriever": names[r],
                         "Hit Rate@3": sum(1 for x in ranks[r] if x and x <= 3) / len(golden),
                         "MRR": sum(1 / x if x else 0 for x in ranks[r]) / len(golden)} for r in RETRIEVERS])
print(rank_df.to_string(index=False))
print(summary.round(4).to_string(index=False))
write_auto_section(REPORT, "retrieval", "\n\n".join([
    "Rank of the expected document in each retriever's top 10 (\"miss\" = not in the top 10):",
    md_table(rank_df),
    md_table(summary),
    "Hit Rate@3 = share of questions whose expected document is ranked 1 to 3; MRR = mean of 1/rank (0 for a miss).",
]))
print(f"Report tables written to {REPORT}")
