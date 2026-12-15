"""The support assistant (Part D task 4) and its full guarded pipeline (used by the Part E API).

answer(question)       best retriever -> augmented prompt -> local model (or stub)
threshold refusal      top dense cosine similarity below THRESHOLD -> fixed refusal, no generation
support_ask(message)   input guards -> retrieval + threshold guard -> answer -> output guard
judge(...)             the five-dimension LLM judge from prompts/judge_rubric.txt
"""
import json
import re

from app.llm import generate
from app.retrieval import dense_search, hybrid_search, load_corpus
from guardrails.input_guard import check_injection, moderate
from guardrails.output_guard import guard_output

REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD = 0.25            # chosen by the sweep in scripts/partD_assistant_eval.py
BEST_RETRIEVER = hybrid_search  # best MRR in task 3 (the guard itself uses the dense similarity)
CONTEXT_K = 3


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def top_similarity(question: str) -> float:
    hits = dense_search(question, k=1)
    return hits[0][1] if hits else 0.0


def answer(question: str, threshold: float = THRESHOLD) -> dict:
    """Retrieve, apply the similarity-threshold guard, then generate a grounded answer."""
    sim = top_similarity(question)
    if sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": sim, "context": ""}
    ids, docs, _ = load_corpus()
    text_of = dict(zip(ids, docs))
    hits = BEST_RETRIEVER(question, k=CONTEXT_K)
    context = "\n".join(text_of[d] for d, _ in hits)
    prompt = _read("prompts/rag_answer.txt").replace("{context}", context).replace("{question}", question)
    return {"answer": generate(prompt, task="answer"), "refused": False, "sources": [d for d, _ in hits],
            "top_similarity": sim, "context": context}


def support_ask(message: str) -> dict:
    """Full pipeline behind POST /support/ask."""
    injection = check_injection(message)
    moderation = moderate(message)
    decisions = {"injection_level1": injection["level1"], "injection_level2": injection["level2"],
                 "moderation": moderation["action"], "threshold_refused": False, "output_masked": [],
                 "output_links_removed": []}
    if injection["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
    if moderation["action"] in ("support", "block"):
        return {"answer": moderation["reply"], "refused": True, "sources": [], "guardrails": decisions}
    result = answer(message)
    decisions["threshold_refused"] = result["refused"]
    cleaned = guard_output(result["answer"])
    decisions["output_masked"], decisions["output_links_removed"] = cleaned["masked"], cleaned["removed_links"]
    return {"answer": cleaned["text"], "refused": result["refused"], "sources": result["sources"],
            "guardrails": decisions}


def judge(question: str, context: str, reference: str, answer_text: str) -> dict:
    """Score an answer on five 1-5 dimensions; returns the parsed JSON (or None scores if invalid)."""
    prompt = (_read("prompts/judge_rubric.txt").replace("{question}", question).replace("{context}", context)
              .replace("{reference}", reference).replace("{answer}", answer_text))
    raw = generate(prompt, task="judge")
    match = re.search(r"\{.*\}", raw, flags=re.S)
    try:
        return json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
