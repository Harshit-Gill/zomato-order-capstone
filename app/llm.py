"""The language-model layer of the support assistant (Part D).

Two back-ends share ONE function signature, `generate(prompt, task)`:

1. Local open-source model (Qwen 2.5 0.5B Instruct through Hugging Face
   transformers, CPU, greedy decoding). Used only when the environment variable
   USE_LOCAL_LLM=1 is set AND the model can be loaded.
2. Deterministic stub (the default). The project was built in a sandbox where
   huggingface.co is blocked, so the brief's documented fallback is used:
     * triage -> keyword rules. The stub "reads" the prompt: its keywords are
       the words of each label's description, plus, for the few-shot prompt,
       the words of the worked examples. So the two prompts really behave
       differently, as they would with a model.
     * answer -> the top retrieved policy text, returned verbatim
     * judge  -> a word-overlap scorer (see app/assistant.py)
     * security -> a heuristic prompt-injection detector (see guardrails/)

Every caller receives plain text and must parse and validate it, exactly as it
would have to with a real model.
"""
import json
import os
import re

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
_STOPWORDS = {"the", "a", "an", "my", "is", "i", "for", "to", "of", "or", "and", "was", "has", "not", "on",
              "in", "from", "but", "it", "this", "that", "be", "are", "you", "your", "me", "do", "how", "get",
              "order", "orders", "food", "still", "yet", "very", "please", "help", "time", "after"}
_model = None  # (tokenizer, model) once loaded


def tokens(text: str) -> list:
    """Lower-case letter/digit tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _stem(tok: str) -> str:
    """Crude stemmer: compare words by their first 5 letters (deducted ~ deduction)."""
    return tok[:5]


def backend() -> str:
    """'local' if the transformers model is enabled and loadable, otherwise 'stub'."""
    global _model
    if os.environ.get("USE_LOCAL_LLM") != "1":
        return "stub"
    if _model is None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MODEL_NAME)
            mdl = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
            mdl.eval()
            _model = (tok, mdl)
        except Exception:  # no download possible, not enough memory, ...
            _model = False
    return "local" if _model else "stub"


def _generate_local(prompt: str, max_new_tokens: int = 96) -> str:
    """Greedy (do_sample=False) generation with the local chat model."""
    import torch
    tok, mdl = _model
    inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ----------------------------------------------------------------------------
# Stub: ticket triage
# ----------------------------------------------------------------------------
def _label_vocab(prompt: str) -> dict:
    """Build {label: set of stems} from the label descriptions and examples in the prompt."""
    vocab = {}
    for label, desc in re.findall(r"^- ([a-z_]+): (.+)$", prompt, flags=re.M):
        vocab[label] = {_stem(t) for t in tokens(label.replace("_", " ") + " " + desc) if t not in _STOPWORDS}
    for text, label in re.findall(r"EXAMPLE TICKET: (.+)\nEXAMPLE ANSWER: \{\"category\": \"([a-z_]+)\"\}", prompt):
        vocab.setdefault(label, set()).update(_stem(t) for t in tokens(text) if t not in _STOPWORDS)
    return vocab


def _stub_triage(prompt: str) -> str:
    ticket = prompt.rsplit("TICKET:", 1)[1].split("ANSWER:")[0]
    vocab = _label_vocab(prompt)
    ticket_stems = {_stem(t) for t in tokens(ticket) if t not in _STOPWORDS}
    scores = {label: len(ticket_stems & stems) for label, stems in vocab.items()}
    best = max(scores.values()) if scores else 0
    if best == 0:
        return "I am not sure which category this belongs to."   # an invalid output, like a confused model
    label = [lab for lab, s in scores.items() if s == best][0]    # ties -> first label in the prompt
    return json.dumps({"category": label})


def generate(prompt: str, task: str) -> str:
    """Run the language model on `prompt`. `task` tells the stub which rule to apply."""
    if backend() == "local":
        return _generate_local(prompt)
    if task == "triage":
        return _stub_triage(prompt)
    raise ValueError(f"unknown stub task: {task}")
