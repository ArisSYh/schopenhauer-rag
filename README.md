# schopenhauer-rag — Grounded Q&A over *The Wisdom of Life* (ch. 1–3)

A retrieval-augmented question-answering system that answers **only from the book** — every claim carries a verifiable citation, out-of-scope questions are refused instead of confabulated, and every number below comes from a reproducible evaluation harness, not vibes.

**中文版见 [README.zh.md](README.zh.md)。**

## Why this matters

Most demo RAG systems optimize the happy path. This project optimizes the paths that decide whether a real deployment is *trusted*:

- **Verified citations, at runtime.** Every `[...]` citation in an answer is parsed and checked against the evidence actually retrieved. Stitched references (file name from chunk A, number from chunk B), out-of-range numbers and range citations are rejected; the model gets one corrective retry, and a still-failing answer is explicitly labeled *unverified* instead of being presented as fact. The same checker runs in the CLI, the API, and the test suite — one validation path, no test-only quality.
- **Scope management as a feature.** The corpus covers only three chapters. Questions about chapter 4, uncollected authors (Zhuangzi, Nietzsche, Kant), or topics the book never discusses (the nature of love, desire taxonomy) are **refused at the gate** — a person-name coverage check decides by *whether the named entity appears in any retrieved evidence*, decoupled from similarity-score thresholds. When evidence covers only part of a question, the system answers the covered part and names the gap. Refusing well is as much a customer-expectation skill as answering well.
- **Decisions measured, then made.** An A/B harness runs identical questions through the production retrieval path (A) and a stuff-the-whole-corpus baseline (B). Result on this corpus: no reproducible accuracy difference, a **22× prompt-token difference**, and a ~14× latency difference — so the architecture choice is a *cost* decision with numbers attached, not a default. The baseline arm also turned out to be layout-sensitive (its refusal threshold drifted between runs), which is itself a finding about what is and isn't a stable reference.

## Demo

![Demo: ask a question, get an answer whose citation is verified at runtime; out-of-scope questions are refused by the gate](docs/demo.gif)

Ask a question, get an answer with a citation that has been machine-verified against the retrieved evidence:

```text
$ python rag_demo.py "叔本华用钟摆比喻说明什么？" --generate

=== 回答 ===
叔本华用钟摆比喻说明人生在痛苦和无聊之间来回摆动。[02_什么是人格.txt#02_什么是人格:028]

[引用校验] 通过：1 个引用均指向检索证据。
```

Ask about something the book doesn't cover, and the gate refuses instead of improvising:

```text
$ python rag_demo.py "庄子对快乐的看法是什么？"

证据不足：当前前三章没有足够依据回答，或请换一种方式提问。
```

## Quickstart

Python 3.9+, dependencies in `requirements.txt` (pinned) and `requirements.lock.txt` (full snapshot):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python rag_demo.py "为什么叔本华认为人格影响幸福？"
```

Generation runs through a local Ollama (`qwen2.5:14b` by default; no model weights in this repo). `.venv/` and `.rag_index/` are rebuildable artifacts, both gitignored.

Optional web service (FastAPI + single-page evidence viewer):

```bash
.venv/bin/pip install -r requirements-serve.txt
.venv/bin/python -m schopenhauer_rag.service --port 8000   # then open http://localhost:8000
```

## Architecture

```text
text files → heading extraction (chapter/section → metadata) → paragraph chunking
           → contextual prefix embedding (titles indexed, body kept clean)
           → semantic recall + rare-term lexical anchoring (hybrid)
           → annotation demotion → chapter diversification → top-k
           → adjacent-chunk expansion → evidence gate → prompt / Ollama
```

Key design decisions (each one was a response to a measured failure — see *Evaluation*):

- **Contextual prefix embedding.** `index_text = chapter / section heading + body` is what gets vectorized; `chunk.text` stays clean for citation display. Section-heading keywords (e.g. “钟摆” / pendulum) stay retrievable.
- **Hybrid retrieval.** Cosine similarity plus lexical anchoring for rare terms (corpus-vocabulary max-match segmentation, df ≤ 18%, weight 0.25, denominator capped at 3) recovers entity questions (Cervantes, Metrodorus) that pure embedding missed; quoted phrases get +0.15.
- **Adjacent-chunk expansion.** The two same-file successors of the top hit are added back as context, fixing list-style evidence truncated by top-k.
- **Evidence gate (top-k, any-block-passes).** Term coverage, annotation suppression, missing-entity check, chapter-existence check (ask for chapter 4 → refuse), and a person-name coverage check (jieba NER; silently degrades if jieba is absent). Zhuangzi/“happiness” scores *higher* than legitimate questions under pure thresholds, which is why the person-name rule decides by entity coverage instead of score.
- **Conditional gap declaration.** The prompt requires naming an uncovered sub-question only when the question is genuinely multi-part and partially covered, and *forbids* “gap” closers on fully covered questions — an earlier unconditional wording made the model append fake gaps to complete answers.
- **Runtime citation verification.** Described above; implementation in `schopenhauer_rag/generation.py` (`check_citations`, `ask_with_citation_check`), unit-tested without a model in `tests/test_citations.py`.

Every chunk carries source file, stable block id, chapter id/title, section title, paragraph id, character span, source-document SHA-256 and an access-group label as metadata.

## Does retrieval pay off here?

The corpus is only ~22.7k characters (~15k tokens) — it fits whole into qwen2.5:14b's context. So “use retrieval” itself had to be justified. `tests/run_full_context_ab.py` runs both arms on identical questions with rules text from a single source (`generation._rules`), differing only in context strategy; token counts come from Ollama's own `prompt_eval_count`.

10-question generation set: retrieval **9/10** vs full-context **10/10**, at **786 vs 19,758** average prompt tokens. 24-question held-out set: 17/24 both arms (after human review ~21 vs ~19), at **896 vs 19,762** tokens and 170s vs 292s. The full-context arm's refusal threshold drifted between prompt layouts (19→17), so it is not a stable reference. Supported conclusion: on this corpus, accuracy is a wash and cost is not — **retention of retrieval is a cost decision; the baseline's real value is diagnosing what retrieval missed** (its single win: an adjacent chunk about children-as-property that top-k dropped).

## Evaluation & results

```bash
.venv/bin/python tests/run_eval.py --split dev    # 52 dev cases: retrieval+gating (tuning set)
.venv/bin/python tests/run_eval.py --split test   # 24 held-out cases: acceptance runs only
.venv/bin/python tests/run_generation_eval.py     # generation eval (needs local Ollama)
.venv/bin/python tests/test_citations.py          # citation checker unit tests (no model)
```

| What | Result | Notes |
|---|---|---|
| Retrieval/gating, dev (52) | **52/52** | six improvement rounds from an honest 41/52 first pass |
| Retrieval/gating, held-out (24) | **16/24** | failures disclosed and attributed, not hidden — see below |
| Generation (10) | **9/10** | the one miss is a diagnosable adjacent-chunk recall gap |

Methodology guardrails, because a pass rate is only as trustworthy as the process around it:

- **Frozen dev/test split.** The 52 dev cases were seen during tuning; the 24 held-out cases were authored fresh, labeled against the chunk manifest, and are not used for tuning. The held-out failures (paraphrase recall ×2, cross-section recall, partial-coverage false-refusal, and three semantic-similar out-of-domain questions the gate let through) are the project's public known-issues list and the target of future dev-side work.
- **Label changes are audited.** Every annotation edit is recorded in `tests/LABEL_CHANGELOG.md`, including a case where a label was weakened to match system behavior and later reverted once the system could honestly refuse — with the lesson written down.
- **Numbers are reproducible.** `temperature=0` for generation, a fingerprinted on-disk vector index, pinned dependencies, and unit tests for the citation checker and gap detector that need no model.

Historical narrative (41/52 → 52/52, what each round fixed, the five label corrections) lives in `tests/TEST_RESULTS.md` — kept because the *debugging* is the résumé.

## Corpus attribution & license

`data/` contains excerpts of *The Wisdom of Life* (《人生的智慧》, Arthur Schopenhauer, trans. Wei Qichang, Shanghai People's Publishing House), chapters 1–3, manually transcribed for **personal study and technical evaluation only**. Translation rights belong to the translator and publisher; no rights are asserted. If you are a rights holder and want this removed, please open an issue or contact the repo owner.

Code is MIT-licensed (see [LICENSE](LICENSE)); the corpus text is explicitly **not** covered by MIT. Details in [data/README.md](data/README.md).

## Roadmap

Tracked as GitHub issues — current themes: cross-encoder reranker to replace hand-tuned ranking weights, ±1 adjacent-chunk window, chapter-4 corpus, query logging to grow the eval set from real usage, and deployment packaging.

## Modules

`schopenhauer_rag/`: `corpus.py` (loading/cleaning/heading extraction/chunking), `retrieval.py` (hybrid recall + gating), `index_store.py` (fingerprinted vector cache, atomic write + file lock), `generation.py` (prompt + Ollama + citation verification), `cli.py` / `rag_demo.py` (entry points), `service.py` (optional FastAPI). Original requirements & module boundaries: [REQUIREMENTS_AND_ARCHITECTURE.md](REQUIREMENTS_AND_ARCHITECTURE.md).
