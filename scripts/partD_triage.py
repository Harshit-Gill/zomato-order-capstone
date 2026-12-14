"""Part D task 1: evaluate the zero-shot and few-shot triage prompts on 100 tickets.

Run from the repository root:
    PYTHONPATH=. python scripts/partD_triage.py
"""
import re

import pandas as pd

from app.llm import backend
from app.triage import LABELS, classify_ticket, load_prompt
from src.report_utils import md_table, write_auto_section

REPORT = "reports/partD_support_assistant.md"
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)            # THE evaluation sample
eval_texts = set(sample["text"])

prompts = {"zero-shot": load_prompt("prompts/triage_zero_shot.txt"),
           "few-shot": load_prompt("prompts/triage_few_shot.txt")}

# The few-shot examples must not appear (as TEXT, not ticket_id) in the evaluation sample.
examples = re.findall(r"EXAMPLE TICKET: (.+)", prompts["few-shot"])
assert len(examples) == 6
assert not set(examples) & eval_texts, "a few-shot example text occurs in the evaluation sample"
unused_per_cat = {c: len(set(g.text) - eval_texts) for c, g in tickets.groupby("category")}
assert min(unused_per_cat.values()) >= 11
print(f"LLM back-end: {backend()} | {tickets.text.nunique()} distinct ticket texts | few-shot examples "
      f"text-disjoint from the 100 evaluation tickets: OK | unused texts per category {unused_per_cat}")

sections = [f"LLM back-end used for this run: **{backend()}** (see README). Evaluation sample: "
            f"`tickets.sample(100, random_state=42)`; class counts "
            f"{sample.category.value_counts().to_dict()}. The six few-shot example texts were asserted "
            f"to be absent from the sample's texts: {examples}."]
summary = []
for name, prompt in prompts.items():
    pred = [classify_ticket(t, prompt) for t in sample["text"]]
    y_pred = [p["category"] if p["valid"] else "INVALID" for p in pred]
    y_true = sample["category"].tolist()
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    invalid = y_pred.count("INVALID") / len(y_pred)
    per_class = []
    for lab in LABELS:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
        n_pred, n_true = y_pred.count(lab), y_true.count(lab)
        per_class.append({"label": lab, "support": n_true, "precision": tp / n_pred if n_pred else 0.0,
                          "recall": tp / n_true if n_true else 0.0})
    cm = pd.crosstab(pd.Categorical(y_true, LABELS), pd.Categorical(y_pred, LABELS + ["INVALID"]),
                     rownames=["actual"], colnames=["predicted"], dropna=False)
    summary.append({"prompt": name, "accuracy": acc, "invalid-output rate": invalid})
    print(f"{name:<10} accuracy {acc:.2f} | invalid outputs {invalid:.2f}")
    sections += [f"#### {name} prompt", f"Accuracy **{acc:.2f}**, invalid-output rate **{invalid:.2f}** "
                 f"(an invalid output counts as wrong).", md_table(pd.DataFrame(per_class)),
                 "Confusion matrix (rows = actual, columns = predicted; the extra INVALID column counts "
                 "outputs that were not valid JSON with an allowed label):",
                 md_table(cm.reset_index().rename(columns={"index": "actual"}), floatfmt="{:.0f}")]
write_auto_section(REPORT, "triage", "\n\n".join([md_table(pd.DataFrame(summary))] + sections))
print(f"Report tables written to {REPORT}")
