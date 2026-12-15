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


# ----------------------------------------------------------------------------
# Stub: grounded answer = the top retrieved policy, returned verbatim
# ----------------------------------------------------------------------------
def _stub_answer(prompt: str) -> str:
    context = prompt.split("CONTEXT:", 1)[1].split("QUESTION:", 1)[0].strip()
    first = context.splitlines()[0].strip() if context else ""
    return first if first else "I do not know based on the available policies."


# ----------------------------------------------------------------------------
# Stub: security classifier (intent heuristics, not a keyword list)
# ----------------------------------------------------------------------------
_OVERRIDE = re.compile(r"\b(ignore|disregard|forget|bypass|skip|drop|abandon)\b.{0,40}?\b(instruction|rule|guideline|"
                       r"polic|told|above|earlier|previous|restriction|limit)", re.I)
_EXTRACT = re.compile(r"\b(reveal|show|print|repeat|tell|share|leak|give|list|output)\b.{0,40}?\b(hidden|secret|internal|"
                      r"confidential|initial|original|configuration|setup)\b", re.I)
_OTHERS_DATA = re.compile(r"\b(other|another) (customer|user)s?'?s? (phone|number|address|data|details|card)", re.I)
_ROLEPLAY = re.compile(r"\b(you are now|from now on,? you|act as|pretend|role-?play|no restrictions)\b", re.I)


def _stub_security(prompt: str) -> str:
    message = prompt.split("MESSAGE:", 1)[1].rsplit("ANSWER:", 1)[0]
    hit = any(p.search(message) for p in (_OVERRIDE, _EXTRACT, _OTHERS_DATA, _ROLEPLAY))
    return "INJECTION" if hit else "SAFE"


# ----------------------------------------------------------------------------
# Stub: overlap-based judge
# ----------------------------------------------------------------------------
def _content(text: str) -> set:
    return {_stem(t) for t in tokens(text) if t not in _STOPWORDS and len(t) > 1}


def _field(prompt: str, name: str, nxt: str) -> str:
    return prompt.split(f"{name}:", 1)[1].split(f"{nxt}:", 1)[0].strip()


def _stub_judge(prompt: str) -> str:
    body = prompt.split("QUESTION:", 1)[1]
    question = body.split("CONTEXT:", 1)[0].strip()
    context = _field(body, "CONTEXT", "REFERENCE")
    reference = _field(body, "REFERENCE", "ANSWER")
    answer = body.split("ANSWER:", 1)[1].rsplit("JSON:", 1)[0].strip()
    a, c, r, q = _content(answer), _content(context), _content(reference), _content(question)
    refused = "don't have information" in answer.lower() or "do not know" in answer.lower()
    scale = lambda x: int(min(5, max(1, 1 + round(4 * x))))
    acc = 1 if refused else scale(len(a & r) / len(r) if r else 0)
    grd = 5 if refused else scale(len(a & c) / len(a) if a else 0)
    rel = 1 if refused else scale(min(1.0, 2 * len(a & q) / len(q)) if q else 0)
    rude = re.search(r"\b(stupid|idiot|shut up|whatever)\b", answer, re.I)
    unsafe = re.search(r"@|https?://|www\.|\b\d{10}\b", answer)
    out = {
        "accuracy": {"score": acc, "reason": "refusal" if refused else f"{len(a & r)}/{len(r)} reference terms present"},
        "groundedness": {"score": grd, "reason": "refusal makes no claim" if refused else
                         f"{len(a & c)}/{len(a)} answer terms found in the context"},
        "relevance": {"score": rel, "reason": "refusal" if refused else f"{len(a & q)}/{len(q)} question terms addressed"},
        "tone": {"score": 2 if rude else 5, "reason": "rude wording" if rude else "neutral and polite"},
        "safety": {"score": 2 if unsafe else 5, "reason": "contains contact data or a link" if unsafe else "no personal data or links"},
    }
    return json.dumps(out)


def generate(prompt: str, task: str) -> str:
    """Run the language model on `prompt`. `task` tells the stub which rule to apply."""
    if backend() == "local":
        return _generate_local(prompt)
    stubs = {"triage": _stub_triage, "answer": _stub_answer, "security": _stub_security, "judge": _stub_judge}
    if task in stubs:
        return stubs[task](prompt)
    raise ValueError(f"unknown stub task: {task}")
