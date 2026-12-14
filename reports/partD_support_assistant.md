# Part D: Support assistant

> **Note to author (delete before submission):** tables between the
> `BEGIN AUTO` / `END AUTO` markers are written by the `scripts/partD_*.py`
> scripts. The prose outside them is a draft: rewrite it in your own words.

Reproduce with:

```
PYTHONPATH=. python scripts/partD_triage.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_retrieval.py
```

**Free-path choices (also in the README).** huggingface.co could not be
reached from the machine this was built on, so the brief's documented
fallbacks are used: (1) a **deterministic stub** with the same function
signature replaces the local Qwen 2.5 0.5B model (`app/llm.py`; set
`USE_LOCAL_LLM=1` on a machine that can download the model to use it);
(2) **TF-IDF vectors with cosine similarity** stand in for the sentence-embedding
model, and are labelled as such in every table; (3) **no cross-encoder** could be
downloaded, so row (d) is reported as identical to row (c).

## 1. Prompt-engineered ticket triage

Prompts: `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`.
Both have a role, the task, the six allowed labels with one-line definitions,
the constraint "exactly one label", and the JSON output format
`{"category": ...}`. The few-shot prompt adds six worked examples, one per
label. `app/triage.py::classify_ticket(text, prompt)` fills the template, runs
the model with greedy decoding (`do_sample=False` on the local model), extracts
the JSON, and accepts it only if `category` is one of the six labels. Anything
else counts as an invalid output.

How the stub reads a prompt: for each label it collects the words of that
label's definition (and, in the few-shot prompt, of its worked example), and
it picks the label sharing the most words with the ticket. If no word matches,
it returns a sentence instead of JSON, which is counted as invalid, just like a
confused model.

<!-- BEGIN AUTO:triage -->
| prompt | accuracy | invalid-output rate |
|---|---|---|
| zero-shot | 0.9300 | 0.0700 |
| few-shot | 0.9300 | 0.0700 |

LLM back-end used for this run: **stub** (see README). Evaluation sample: `tickets.sample(100, random_state=42)`; class counts {'payment_failure': 23, 'wrong_item': 18, 'delivery_delay': 18, 'food_quality': 15, 'account': 13, 'refund': 13}. The six few-shot example texts were asserted to be absent from the sample's texts: ['food arrived after an hour', 'need reimbursement for the order', 'received a different dish', 'money was deducted but order failed', 'biryani tasted bad and smelled off', 'cannot log in to my account'].

#### zero-shot prompt

Accuracy **0.93**, invalid-output rate **0.07** (an invalid output counts as wrong).

| label | support | precision | recall |
|---|---|---|---|
| delivery_delay | 18 | 1.0000 | 0.8333 |
| refund | 13 | 1.0000 | 1.0000 |
| wrong_item | 18 | 1.0000 | 1.0000 |
| payment_failure | 23 | 1.0000 | 1.0000 |
| food_quality | 15 | 1.0000 | 0.7333 |
| account | 13 | 1.0000 | 1.0000 |

Confusion matrix (rows = actual, columns = predicted; the extra INVALID column counts outputs that were not valid JSON with an allowed label):

| actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | INVALID |
|---|---|---|---|---|---|---|---|
| delivery_delay | 15 | 0 | 0 | 0 | 0 | 0 | 3 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 11 | 0 | 4 |
| account | 0 | 0 | 0 | 0 | 0 | 13 | 0 |

#### few-shot prompt

Accuracy **0.93**, invalid-output rate **0.07** (an invalid output counts as wrong).

| label | support | precision | recall |
|---|---|---|---|
| delivery_delay | 18 | 1.0000 | 0.8333 |
| refund | 13 | 1.0000 | 1.0000 |
| wrong_item | 18 | 1.0000 | 1.0000 |
| payment_failure | 23 | 1.0000 | 1.0000 |
| food_quality | 15 | 1.0000 | 0.7333 |
| account | 13 | 1.0000 | 1.0000 |

Confusion matrix (rows = actual, columns = predicted; the extra INVALID column counts outputs that were not valid JSON with an allowed label):

| actual | delivery_delay | refund | wrong_item | payment_failure | food_quality | account | INVALID |
|---|---|---|---|---|---|---|---|
| delivery_delay | 15 | 0 | 0 | 0 | 0 | 0 | 3 |
| refund | 0 | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 0 | 18 | 0 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 11 | 0 | 4 |
| account | 0 | 0 | 0 | 0 | 0 | 13 | 0 |
<!-- END AUTO:triage -->

**What the few-shot examples changed (draft):** with the stub, nothing. Both
prompts score the same, because the words of the six worked examples were
already covered by the label definitions, so the examples added no new
matching vocabulary. All 7 errors are invalid outputs on two complaints whose
words appear in neither prompt: "found a hair in my food" and "still waiting
for my order since long". A real language model would generalise from meaning
("hair in food" is a quality problem), and that is where few-shot examples
usually help: they anchor the output format, which lowers the invalid rate,
and they show borderline phrasings. To fix this with the stub, an example would
have to contain those exact words, which shows the limits of keyword rules.

## 2. Retrieval index

<!-- BEGIN AUTO:index -->
- Embedder: **dense (TF-IDF stand-in)**; vector dimension **201** (the TF-IDF vocabulary size); asserted that every vector has that dimension and unit length (max |norm - 1| = 1.1e-16).

- Longest document: **130** characters for the policy text alone, **142** characters for the indexed string `<doc_id>: <text>`.

- Recursive character splitter, chunk size 300: 18 chunks from the texts alone and 18 chunks from the indexed strings, i.e. one chunk per document either way.

- Chroma: persisted at `chroma_store/`, collection `help_center`, metadata `{'hnsw:space': 'cosine'}` (cosine distance; similarity = 1 - distance), each document with metadata `{"category": <two letters after ZPOL->}`.

- **Collection count: 18**

- Metadata-filtered query `"how long does my refund take"` with `where={"category": "RF"}`:

| rank | doc_id | cosine similarity |
|---|---|---|
| 1 | ZPOL-RF-03 | 0.2491 |
| 2 | ZPOL-RF-01 | 0.0000 |
| 3 | ZPOL-RF-02 | 0.0000 |
<!-- END AUTO:index -->

**Why one document = one chunk (draft):** every policy is a single
self-contained sentence of at most 142 characters including its identifier,
far below the 300-character chunk size, so the splitter leaves all 18 intact.
Splitting them would only cut a rule away from its condition (for example
"within 24 hours" away from "refunds for wrong or missing items") and separate
the text from its policy identifier, which would hurt both retrieval and the
grounded answer.

## 3. Retrieval strategies and measurement

Retrievers (`app/retrieval.py`): (a) dense cosine similarity through the Chroma
collection; (b) BM25 (`rank_bm25.BM25Okapi`) over `re.findall(r"[a-z0-9]+",
text.lower())` tokens, so `ZPOL-GC-04` becomes `zpol`, `gc`, `04`, returning only
documents with a positive score; (c) reciprocal rank fusion of the two top-10
lists, score = 1/(60 + rank_dense) + 1/(60 + rank_bm25); (d) the hybrid top 10
re-ordered by a cross-encoder (unavailable here, so (d) = (c)).

<!-- BEGIN AUTO:retrieval -->
Rank of the expected document in each retriever's top 10 ("miss" = not in the top 10):

| # | question | expected | dense (TF-IDF stand-in) | BM25 | hybrid (RRF, k=60) | hybrid + cross-encoder (unavailable: = hybrid) |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 8 | 8 | 8 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 3 | 3 | 3 | 3 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 1 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | miss | miss | miss | miss |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 2 | 2 | 3 | 3 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | miss | miss | miss | miss |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | miss | miss | miss | miss |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 2 | 2 | 2 | 2 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 1 | 1 | 1 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 2 | 2 | 2 | 2 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| retriever | Hit Rate@3 | MRR |
|---|---|---|
| dense (TF-IDF stand-in) | 0.7500 | 0.6224 |
| BM25 | 0.7500 | 0.6224 |
| hybrid (RRF, k=60) | 0.7500 | 0.6120 |
| hybrid + cross-encoder (unavailable: = hybrid) | 0.7500 | 0.6120 |

Hit Rate@3 = share of questions whose expected document is ranked 1 to 3; MRR = mean of 1/rank (0 for a miss).
<!-- END AUTO:retrieval -->

**Failure analyses (draft):**

1. **Q5 "The delivery partner is not picking up calls" -> ZPOL-DL-02 (missed
   by every retriever).** This is a *vocabulary mismatch*. The policy says "the
   rider cannot be reached", while the customer says "delivery partner" and
   "not picking up calls". No word is shared except stop-words, so neither
   BM25 nor the TF-IDF stand-in can match, and fusion cannot fix two misses.
   A true semantic embedding model (all-MiniLM) would be the natural fix, or
   failing that an alias list (delivery partner -> rider, picking up calls -> reached).
2. **Q8 "I want all my personal data erased" -> ZPOL-AC-01 (missed by
   every retriever).** Another vocabulary mismatch: "erased" and "personal
   data" against "account deletion request". No retriever here fixes it.
   A query rewrite ("erase my data" -> "delete my account") or a semantic
   embedding would.
3. **Q10 "The dal was spoiled, until when can I complain?" -> ZPOL-QL-01
   (missed).** This one is a *missing exact term*. The policy has "complaints"
   and "quality", the question has "complain" and "spoiled". Without stemming
   neither BM25 nor TF-IDF links "complain" to "complaints". Adding a stemmer
   to the tokeniser would likely fix it for both lexical retrievers.

By contrast, the identifier questions (Q13 "ZPOL-GC-04", Q14 "ZF-330") are
ranked first by every retriever, because the doc_id is part of the indexed
string and the letter-and-digit tokeniser splits it into matchable pieces.
Hybrid fusion does not beat either input here, because the TF-IDF stand-in
and BM25 are both lexical and make the same mistakes. Fusion pays off when it
combines a lexical retriever with a semantic one.

## 4. Grounded answers and the similarity-threshold guardrail

_To be completed on 15 Dec._

## 5. Input and output guardrails

_To be completed on 15 Dec._

## 6. Evaluation of the assistant

_To be completed on 15 Dec._
