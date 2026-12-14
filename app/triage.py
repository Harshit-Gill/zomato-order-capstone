"""Prompt-engineered ticket triage (Part D task 1)."""
import json
import re

from app.llm import generate

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def load_prompt(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def classify_ticket(text: str, prompt: str) -> dict:
    """Classify one ticket with a prompt template containing the placeholder {ticket}.

    The model runs with greedy decoding (do_sample=False). Its raw output must be
    JSON with a single key "category" whose value is one of the six labels;
    anything else is counted as an invalid output (category None).
    """
    raw = generate(prompt.replace("{ticket}", text), task="triage")
    match = re.search(r"\{.*?\}", raw, flags=re.S)   # tolerate text around the JSON object
    category = None
    if match:
        try:
            value = json.loads(match.group(0)).get("category")
            category = value if value in LABELS else None
        except (json.JSONDecodeError, AttributeError):
            category = None
    return {"category": category, "valid": category is not None, "raw": raw}
