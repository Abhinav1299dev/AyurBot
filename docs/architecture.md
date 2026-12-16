# AyurBot architecture

This document explains how AyurBot is put together, why the main design decisions were made, what the system cannot do, and how it could grow into a production system.

## Data flow

```mermaid
flowchart LR
    U[User question] --> V[Validate and clean input]
    V --> N[Rule-based NER<br/>dictionary + dosage regex]
    V --> R{Retrieval mode}
    R -->|model loaded| S[Semantic search<br/>MiniLM embeddings]
    R -->|model unavailable| L[BM25 lexical search]
    N --> SEL[Select entries<br/>named entities first]
    S --> SEL
    L --> SEL
    SEL --> T[Template answer<br/>relations, cards, safety notices]
    T --> UI[Gradio UI<br/>chat, highlights, audit tables, status]
    KB[(data/herbs.json)] -.loaded once.-> N
    KB -.embedded once.-> S
    KB -.indexed once.-> L
```

Everything to the right of the knowledge base is built once in `AyurBotService.__init__` (`src/service.py`): the JSON is parsed and validated, the NER patterns are compiled, the BM25 index is built, and, if possible, the embedding model is loaded and every entry is embedded. A question then costs one regex pass, one query embedding (or a BM25 scoring pass) and string formatting. On a laptop CPU that is typically a few milliseconds in lexical mode and tens of milliseconds in semantic mode.

## Modules

**`config.py`** holds every tunable value in a frozen `Settings` dataclass. Values come from defaults, then a local `.env` file, then real environment variables. Each value is range-checked; a bad value produces a warning and the default, so a typo never stops the app.

**`src/knowledge_base.py`** reads `data/herbs.json` as UTF-8 (a BOM is accepted, since Windows editors sometimes add one) and validates the whole file before using any of it. It reports all structural problems together with their location, so a student editing the file can fix everything in one pass. Dangling references (a herb pointing at a term id that doesn't exist) are warnings rather than errors. The module also derives two things from the entries: the NER lexicon (every canonical name, synonym, Devanagari form, English name, gloss and botanical name, each tagged with how it should be explained), and one searchable text document per entry for retrieval. Herb documents include the English glosses of their traditional-use terms, which is why a question about "cough" can find Tulsi.

**`src/text_utils.py`** contains `fold_with_map`, the function that keeps highlighting correct. It produces a case-folded, accent-free copy of the text plus a map from each folded character back to its original position. Matching runs on the folded copy and offsets are mapped back, so `Tulasī`, `TULSI` and a decomposed `Tulasi + U+0304` all match and still highlight exactly the characters the user typed. Latin accents are removed, but Devanagari vowel signs are deliberately kept, and they count as part of a word for boundary checks so that `वात` is not found inside `वाता`.

**`src/ner_engine.py`** is a rule-based recogniser, and the UI and code say so; it is not a trained model and does not invent confidence percentages. Each surface form is compiled once into a whole-word regex that tolerates extra spaces or hyphens. For a query, every pattern produces candidate spans; candidates are sorted longest first, then by category specificity (botanical name, herb, dosha, condition, property, concept, dosage), and accepted greedily if they don't overlap an accepted span. This gives "most specific match wins" behaviour (`Holy Basil` beats `Basil`) and guarantees no duplicates or overlaps. Each entity records its exact offsets, the method ("Exact dictionary match (synonym)", "Dictionary match (approximate English gloss)", "Dosage pattern match (regular expression)") and a sentence of evidence. Dosage mentions are recorded only as mentions.

**`src/retrieval_engine.py`** has two retrievers that share nothing. `SemanticRetriever` loads a Sentence Transformers model through an injectable factory, embeds all documents once with L2 normalisation, and answers queries with a single matrix-vector product. Its `initialize` method runs at most once; if loading fails, the state becomes `failed` with the reason, and no request ever triggers another load attempt. Encoding is guarded by a lock so concurrent Gradio workers cannot interleave model calls. If encoding fails at query time, that query is answered lexically; after three such failures the semantic retriever disables itself. `LexicalRetriever` is a pure-Python Okapi BM25 index with a light plural stemmer and stop-word list. BM25 ranks results, but filtering uses a separate, easier-to-explain number: the share of the query's informative words (weighted by inverse document frequency) found in the entry. Unknown query words count against coverage, so "weather in Pune" matches nothing instead of returning a random herb.

The default model factory tries `local_files_only=True` first, so a cached model loads without touching the network; only if that fails (and offline mode is off) does it download. Hugging Face timeouts are bounded through `HF_HUB_ETAG_TIMEOUT` and `HF_HUB_DOWNLOAD_TIMEOUT`.

Persistent embedding caching was considered and rejected for now. With about 60 short entries, embedding the whole knowledge base takes well under a second once the model is loaded, so a disk cache would add invalidation logic (model name, model revision, file hash) without a noticeable benefit. It becomes worthwhile past a few thousand entries; see the roadmap.

**`src/response_engine.py`** turns entities and retrieval results into Markdown using fixed templates. Entries the user named get full "cards"; retrieved entries get cards only when nothing was named, and otherwise are listed as related, so answers stay focused. When the question names a herb together with a dosha, condition term or property, the engine states the relationship recorded in the knowledge base, or states plainly that none is recorded. Safety handling is pattern-based and conservative: emergency language triggers an emergency-services notice; personal questions ("should I take", "I have", "my child") trigger a no-personal-advice notice; detected quantities or dose questions trigger a no-dosing notice; words such as "cure" or "treat" add a reminder that the data is traditional description only. Every answer ends with a short disclaimer, and a fuller one is permanently visible in the UI.

**`src/service.py`** wires everything together and is the only object the UI talks to. Startup never raises: a broken knowledge base puts the service in an error state in which every answer explains what to fix, and an unexpected exception during a question is logged and reported in the chat instead of breaking the session.

**`app.py`** builds the Gradio 6 interface. Submitting uses two chained events: the first appends the user message and clears the box immediately (no queue), and the second computes the answer and refreshes the highlights, tables and status. History is normalised on every turn (Gradio 6 returns message content as lists of text blocks) and capped at `AYURBOT_MAX_HISTORY_MESSAGES`. Before launching, the app finds a free port, starting from the configured one. SSR mode and analytics are turned off so Node.js is not needed and nothing is sent anywhere.

## Knowledge base design

The file has a `schema_version`, a `metadata` block and a flat `entries` list. Flat entries with string ids keep the file easy to edit by hand and make cross-references (herb → condition term, herb → dosha) simple to validate. Herb entries separate the canonical name, Sanskrit names, Devanagari forms, English name and synonyms, because NER explains each kind of match differently. Condition terms carry `approximate_english_terms` and a `mapping_note` stating that the classical term is not equivalent to a modern diagnosis (for example Prameha and diabetes, or Kushtha and leprosy).

All 56 entries are marked `"data_status": "demonstration"`. Their `source` fields describe how they were compiled and point to the Ayurvedic Pharmacopoeia of India as the place to verify them, but `reference` is deliberately `null`: no specific edition, page or study is cited, because none was checked. Safety notes are limited to widely reported cautions and are phrased as reasons to consult a professional, not as complete safety profiles.

## Known limitations

Rule-based NER only knows terms in the knowledge base; it does not handle misspellings ("Ashwaganda"), transliterations that aren't listed, or context (it cannot tell whether "Amrita" refers to Guduchi or is someone's name). The lexical fallback understands words, not meaning, so paraphrases without shared vocabulary may not match. Semantic scores from `all-MiniLM-L6-v2` are tuned for English; the 0.30 threshold is a reasonable starting point but has not been calibrated on a labelled evaluation set, and Hindi or Sanskrit queries in Devanagari rely mostly on NER. Answers are templates, so they read consistently but are not conversational, and the bot has no memory of earlier turns beyond what is displayed. Safety detection uses keyword patterns, which can miss unusual phrasings or flag harmless ones. The knowledge base is small, demonstration-grade and unreviewed by an Ayurveda expert or clinician. None of this has been clinically validated.

## Roadmap

This repository is a working prototype: a validated JSON knowledge base, rule-based NER, semantic search with a lexical fallback, template answers with safety notices, an explainable Gradio interface, a 20-question demonstration evaluation and an offline test suite run in CI. The next steps, roughly in priority order:

1. **Measure before changing.** Grow the built-in evaluation to 50 to 100 labelled questions, calibrate the semantic and lexical thresholds on it, run it in CI, and add a Windows job to the CI matrix.
2. **Better recognition.** Fuzzy matching for misspellings, more transliterations, a small trained NER model (for example spaCy) used alongside the dictionary rules, and a precision/recall report for NER on a labelled set.
3. **Content.** More herbs with real citations, reviewed by a qualified Ayurveda practitioner and a clinician, with a review status (draft, reviewed, approved) on each entry. This depends on outside reviewers and cannot be done by engineering alone.
4. **Retrieval quality.** Hybrid BM25 plus embedding ranking, a cross-encoder re-ranker, a multilingual embedding model for Hindi and Sanskrit, and a persistent embedding cache keyed by model revision and file hash once the knowledge base grows past a few thousand entries.
5. **UI and accessibility.** An accessibility audit against WCAG 2.2 AA and usability testing with real users.
6. **Production readiness.** A separate API backend, authentication, rate limiting, structured logging, metrics, dependency vulnerability scanning and containerised deployment, plus a trained safety classifier alongside the keyword patterns, tested against red-team question sets. A public deployment that gives health information would also need a legal and regulatory review.
7. **Optional grounded generation.** Retrieval-augmented answers from a language model, constrained to cite the retrieved entries, with automated checks that every claim is grounded, behind a feature flag.
