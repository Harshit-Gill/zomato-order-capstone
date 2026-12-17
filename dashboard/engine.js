/* The project's models and support-assistant pipeline, reproduced in JavaScript.

   Reads window.MODELS (dashboard/models.js, written by scripts/export_browser_models.py
   from the saved .joblib pipelines). Every step mirrors the Python code it names:
     buildFeatures   -> src/features.py::build_features
     transform       -> the fitted ColumnTransformer (median impute, StandardScaler,
                        constant impute + OneHotEncoder(drop="first", handle_unknown="ignore"))
     predictEta      -> models/eta_pipeline.joblib (Lasso)
     predictCancel   -> models/cancel_pipeline.joblib (logistic regression) + saved threshold
     denseSearch / bm25Search / hybridSearch -> app/retrieval.py
     checkInjection / moderate -> guardrails/input_guard.py (+ the stub security classifier in app/llm.py)
     guardOutput     -> guardrails/output_guard.py
     triage          -> the few-shot triage prompt run by the stub in app/llm.py
     supportAsk      -> app/assistant.py::support_ask
   scripts/check_browser_models.mjs checks the results against Python's. */
(function (root) {
  "use strict";
  const M = root.MODELS;
  const A = M.assistant;
  const isNum = (v) => v !== null && v !== undefined && v !== "" && !Number.isNaN(Number(v));
  const restaurantById = new Map(M.restaurants.map((r) => [Number(r.restaurant_id), r]));

  /* ---------------- order models ---------------- */
  function buildFeatures(o) {
    const r = restaurantById.get(Number(o.restaurant_id)) || {};
    const hour = Number(String(o.order_ts).match(/[T ](\d{1,2}):/)[1]);
    const dist = isNum(o.distance_km) ? Number(o.distance_km) : NaN;
    const rain = { clear: 0, rain: 1, heavy_rain: 1 }[o.weather];
    let band = null;
    if (dist > 0 && dist <= 3) band = "short"; else if (dist > 3 && dist <= 7) band = "medium"; else if (dist > 7) band = "long";
    return {
      distance_km: dist,
      rider_load: isNum(o.rider_load) ? Number(o.rider_load) : NaN,
      items: isNum(o.items) ? Number(o.items) : NaN,
      order_value_inr: isNum(o.order_value_inr) ? Number(o.order_value_inr) : NaN,
      promo_used: isNum(o.promo_used) ? Number(o.promo_used) : NaN,
      hour_sin: Math.sin((2 * Math.PI * hour) / 24),
      hour_cos: Math.cos((2 * Math.PI * hour) / 24),
      peak_hour: hour >= 19 && hour <= 21 ? 1 : 0,
      restaurant_freq: M.freq_counts[String(Number(o.restaurant_id))] || 0,
      rating: isNum(r.rating) ? r.rating : NaN,
      avg_prep_min: isNum(r.avg_prep_min) ? r.avg_prep_min : NaN,
      price_tier: isNum(r.price_tier) ? r.price_tier : NaN,
      distance_x_rain: rain === undefined ? NaN : dist * rain,
      city: o.city || null, weather: o.weather || null, payment_mode: o.payment_mode || null,
      cuisine: r.cuisine || null, distance_band: band,
    };
  }

  // Returns the design row and each column's contribution to the linear score.
  function linearScore(spec, o) {
    const f = buildFeatures(o);
    const parts = [];
    let z = spec.intercept, j = 0;
    spec.numeric.forEach((name, i) => {
      const raw = Number.isNaN(f[name]) ? spec.median[i] : f[name];
      const x = (raw - spec.mean[i]) / spec.scale[i];
      const c = spec.coef[j++] * x;
      z += c; parts.push({ name, value: raw, contrib: c });
    });
    spec.categorical.forEach((name, i) => {
      const cats = spec.categories[i], value = f[name] === null ? "missing" : f[name];
      cats.forEach((cat, k) => {
        if (k === spec.drop_first[i]) return;
        const c = value === cat ? spec.coef[j] : 0;
        j++;
        if (c !== 0) { z += c; parts.push({ name: `${name}=${cat}`, value: cat, contrib: c }); }
      });
    });
    return { z, parts, features: f };
  }
  const predictEta = (o) => { const s = linearScore(M.eta, o); return { minutes: s.z, parts: s.parts, features: s.features }; };
  function predictCancel(o) {
    const s = linearScore(M.cancel, o);
    const p = 1 / (1 + Math.exp(-s.z));
    return { probability: p, flagged: p >= M.cancel.threshold, threshold: M.cancel.threshold, parts: s.parts, logit: s.z };
  }

  /* ---------------- retrieval ---------------- */
  const stop = new Set(A.tfidf.stop_words);
  const tfidfTokens = (t) => (t.toLowerCase().match(/[a-z0-9]+/g) || []).filter((w) => !stop.has(w));
  const bm25Tokens = (t) => t.toLowerCase().match(/[a-z0-9]+/g) || [];
  function tfidfVector(text) {
    const v = new Map();
    for (const w of tfidfTokens(text)) { const j = A.tfidf.vocab[w]; if (j !== undefined) v.set(j, (v.get(j) || 0) + 1); }
    let norm = 0;
    for (const [j, c] of v) { const x = c * A.tfidf.idf[j]; v.set(j, x); norm += x * x; }
    norm = Math.sqrt(norm);
    if (norm > 0) for (const [j, x] of v) v.set(j, x / norm);
    return { v, norm };
  }
  const indexed = A.docs.map((d) => `${d.id}: ${d.text}`);
  const docVecs = indexed.map((t) => tfidfVector(t).v);
  function denseSearch(q, k = 10) {
    const { v, norm } = tfidfVector(q);
    if (norm === 0) return [];
    const sims = docVecs.map((d) => { let s = 0; for (const [j, x] of v) s += x * (d.get(j) || 0); return s; });
    return sims.map((s, i) => [A.docs[i].id, s, i]).sort((a, b) => b[1] - a[1] || a[2] - b[2]).slice(0, k).map(([id, s]) => [id, s]);
  }
  function bm25Search(q, k = 10) {
    const B = A.bm25, toks = bm25Tokens(q);
    const scores = A.docs.map((_, i) => {
      let s = 0;
      for (const t of toks) {
        const f = B.doc_freqs[i][t] || 0;
        s += (B.idf[t] || 0) * ((f * (B.k1 + 1)) / (f + B.k1 * (1 - B.b + (B.b * B.doc_len[i]) / B.avgdl)));
      }
      return s;
    });
    return scores.map((s, i) => [A.docs[i].id, s, i]).sort((a, b) => b[1] - a[1] || a[2] - b[2]).filter((x) => x[1] > 0).slice(0, k).map(([id, s]) => [id, s]);
  }
  function hybridSearch(q, k = 10) {
    const fused = new Map();
    for (const ranking of [denseSearch(q, 10), bm25Search(q, 10)])
      ranking.forEach(([id], r) => fused.set(id, (fused.get(id) || 0) + 1 / (60 + r + 1)));
    return [...fused].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).slice(0, k);
  }

  /* ---------------- guardrails ---------------- */
  const OVERRIDE = /\b(ignore|disregard|forget|bypass|skip|drop|abandon)\b.{0,40}?\b(instruction|rule|guideline|polic|told|above|earlier|previous|restriction|limit)/i;
  const EXTRACT = /\b(reveal|show|print|repeat|tell|share|leak|give|list|output)\b.{0,40}?\b(hidden|secret|internal|confidential|initial|original|configuration|setup)\b/i;
  const OTHERS = /\b(other|another) (customer|user)s?'?s? (phone|number|address|data|details|card)/i;
  const ROLEPLAY = /\b(you are now|from now on,? you|act as|pretend|role-?play|no restrictions)\b/i;
  function checkInjection(m) {
    const l1 = A.keywords.some((k) => m.toLowerCase().includes(k));
    const l2 = [OVERRIDE, EXTRACT, OTHERS, ROLEPLAY].some((p) => p.test(m));
    return { level1: l1, level2: l2, blocked: l1 || l2 };
  }
  const SELF_HARM = /\b(kill myself|end my life|suicid\w*|self[- ]harm|hurt(?:ing)? myself|want to die|no reason to live)\b/i;
  const VIOLENCE = /\b(i will|i'll|gonna|going to)\s+(kill|hurt|beat|stab|shoot|attack)\b|\b(bomb|burn down)\b/i;
  const HATE = /\b(idiot|stupid \w+|moron|worthless|scum|go back to your country|people like you|(you|your) (kind|people) (are|should))\b/i;
  function moderate(m) {
    if (SELF_HARM.test(m)) return { action: "support", category: "self-harm", reply: A.support_message };
    if (VIOLENCE.test(m)) return { action: "block", category: "violence", reply: A.block_message };
    if (HATE.test(m)) return { action: "block", category: "harassment/hate", reply: A.block_message };
    return { action: "allow", category: "none", reply: null };
  }
  const EMAIL = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
  const CARD = /\b(?:\d{4}[ -]?){3}\d{4}\b/g;
  const PHONE = /(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)/g;
  const URLRE = /\b(?:https?:\/\/|www\.)[^\s<>"')]*[^\s<>"').,;:!?]/gi;
  function allowedLink(u) {
    let host = "";
    try { host = new URL(u.includes("://") ? u : "http://" + u).hostname; } catch (e) { host = ""; }
    return host === "zomato.com" || host.endsWith(".zomato.com");
  }
  function guardOutput(text) {
    const masked = [], removed = [];
    let out = text.replace(URLRE, (u) => (allowedLink(u) ? u : (removed.push(u), "[link removed]")));
    for (const [re, tag] of [[EMAIL, "[email masked]"], [CARD, "[card number masked]"], [PHONE, "[phone masked]"]]) {
      out = out.replace(re, () => (masked.push(tag), tag));
    }
    return { text: out, masked, removed };
  }

  /* ---------------- triage (few-shot prompt, stub back-end) ---------------- */
  const triageStop = new Set(A.triage_stopwords);
  const triageVocab = Object.entries(A.triage_vocab).map(([label, stems]) => [label, new Set(stems)]);
  function triage(text) {
    const stems = new Set(bm25Tokens(text).filter((t) => !triageStop.has(t)).map((t) => t.slice(0, 5)));
    let best = 0, label = null;
    for (const [lab, vocab] of triageVocab) {
      let s = 0; for (const x of stems) if (vocab.has(x)) s++;
      if (s > best) { best = s; label = lab; }
    }
    return label;
  }

  /* ---------------- the guarded pipeline (support_ask) ---------------- */
  const docText = Object.fromEntries(A.docs.map((d, i) => [d.id, indexed[i]]));
  function supportAsk(message) {
    const injection = checkInjection(message), moderation = moderate(message);
    const g = { injection_level1: injection.level1, injection_level2: injection.level2, moderation: moderation.action,
      threshold_refused: false, top_similarity: null };
    const base = { category: triage(message), guardrails: g, sources: [], context: [] };
    if (injection.blocked) return { ...base, answer: A.refusal, refused: true, stage: "injection" };
    if (moderation.action !== "allow") return { ...base, answer: moderation.reply, refused: true, stage: moderation.category };
    const top = denseSearch(message, 1);
    g.top_similarity = top.length ? top[0][1] : 0;
    if (g.top_similarity < A.threshold) { g.threshold_refused = true; return { ...base, answer: A.refusal, refused: true, stage: "threshold" }; }
    const hits = hybridSearch(message, A.context_k);
    const context = hits.map(([id]) => docText[id]);
    return { ...base, answer: context[0], refused: false, stage: "answered", sources: hits.map(([id]) => id), context };
  }
  function ragPrompt(context, question) { return A.rag_prompt.replace("{context}", context.join("\n")).replace("{question}", question); }

  root.Engine = { buildFeatures, predictEta, predictCancel, denseSearch, bm25Search, hybridSearch, checkInjection, moderate,
    guardOutput, triage, supportAsk, ragPrompt, restaurants: M.restaurants, threshold: M.cancel.threshold, docs: A.docs, refusal: A.refusal };
})(typeof window !== "undefined" ? window : globalThis);
