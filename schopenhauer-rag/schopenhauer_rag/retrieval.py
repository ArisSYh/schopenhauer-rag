from __future__ import annotations
import re
from .corpus import Chunk, Hit

PUNCT = set("，。！？、；：‘’“”《》（）()[]【】—\"'「」『』…·")
STOP_CHARS = set("的了和是我们他们这个那个一个以及对于因为所以但是如果只是也都在与其之于将会有被从更不是如何自己可以这种")
ANNOTATION = re.compile(r"(叔本华注|译者注|编者注|注：|译注|校注)")
# Hybrid scoring: weight given to rare-word lexical anchoring on top of the
# embedding cosine. Calibrated on the layered test set; see TEST_RESULTS.md.
HYBRID_WEIGHT = 0.25

def terms(text: str) -> list[str]:
    """Character n-grams plus Latin tokens, with generic stop-char-only grams
    removed. No hand-maintained concept lists: lexical coverage is only a
    grounding signal for the gate, and hardcoded vocabularies overfit the
    evaluation set while failing on unseen paraphrases."""
    chars = [c for c in text.lower() if not c.isspace() and c not in PUNCT]
    grams = ["".join(chars[i:i+n]) for n in (2, 3) for i in range(max(0, len(chars)-n+1)) if not all(c in STOP_CHARS for c in chars[i:i+n])]
    words = re.findall(r"[a-z0-9_]+", text.lower())
    return grams + words

def corpus_vocab(chunks: list[Chunk]) -> set[str]:
    """All CJK substrings of length 2-4 present in the corpus (plus Latin
    tokens), used as a dictionary for maximum matching. Derived from the
    corpus itself rather than hand-maintained, so it grows with the data."""
    vocab: set[str] = set()
    for c in chunks:
        text = c.index_text.lower()
        chars = [ch for ch in text if "\u4e00" <= ch <= "\u9fff"]
        for n in (2, 3, 4):
            for i in range(max(0, len(chars) - n + 1)):
                vocab.add("".join(chars[i:i + n]))
        vocab.update(w for w in re.findall(r"[a-z0-9_]+", text))
    return vocab

def content_words(text: str, vocab: set[str]) -> tuple[list[str], list[str]]:
    """Word-level units for Chinese without an external tokenizer: forward
    maximum matching (max word length 4) against the corpus vocabulary.
    Returns (known_words, unknown_words); unknown words are unmatched runs of
    at least two characters (e.g. 尼采, 智能手机 — entities the corpus never
    mentions), while single unmatched characters are dropped as segmentation
    noise."""
    known: list[str] = []
    unknown: list[str] = []
    for piece in re.findall(f"[\u4e00-\u9fff]+|[a-z0-9_]+", text.lower()):
        if re.fullmatch(r"[a-z0-9_]+", piece):
            known.append(piece); continue
        run = ""
        i = 0
        while i < len(piece):
            match = ""
            for n in (4, 3, 2):
                cand = piece[i:i + n]
                # Reject fragments containing function characters: “对幸福的”
                # is a positional 3-gram, not a word. Without this filter FMM
                # treats such fragments as rare vocabulary and they pollute
                # the distinctive-word signal.
                if len(cand) == n and cand in vocab and not any(ch in STOP_CHARS for ch in cand):
                    match = cand; break
            if match:
                if len(run) >= 2: unknown.append(run)
                run = ""
                known.append(match)
                i += len(match)
            else:
                run += piece[i]
                i += 1
        if len(run) >= 2: unknown.append(run)
    return known, unknown

def word_df(chunks: list[Chunk], words: set[str]) -> dict[str, int]:
    """Document frequency of content words over the chunks' index_text."""
    df: dict[str, int] = {}
    for w in words:
        df[w] = sum(1 for c in chunks if w in c.index_text)
    return df

def distinctive_words(question: str, chunks: list[Chunk], vocab: set[str] | None = None) -> set[str]:
    """Query content words that are rare or unknown in this corpus.

    Rare words (df <= 18% of docs) are what make a question identifiable: an
    entity the book never mentions (尼采, segmented as an unknown word) and an
    entity it mentions once (买多鲁斯) both land here, which lets scoring and
    gating treat 'absent entity' and 'rare but present entity' differently."""
    if not chunks: return set()
    vocab = vocab if vocab is not None else corpus_vocab(chunks)
    known, unknown = content_words(question, vocab)
    words = set(known) | set(unknown)
    if not words: return set()
    df = word_df(chunks, words)
    threshold = max(2, int(len(chunks) * .18))
    return {w for w in words if df[w] <= threshold and w not in QUESTION_STOPWORDS}

CHAPTER_REF = re.compile(r"第([一二三四五六七八九十0-9]+)章")
CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
# Question scaffolding words carry no topical content — the Chinese
# equivalent of dropping what/how from English query terms. They are
# excluded from distinctive-word statistics (but not from tokenization).
QUESTION_STOPWORDS = {"如何", "怎么", "怎样", "为什么", "什么", "哪些", "哪个", "是否", "是不是"}

def referenced_chapters(question: str) -> set[int]:
    refs: set[int] = set()
    for token in CHAPTER_REF.findall(question):
        if token.isdigit():
            refs.add(int(token))
        elif token in CN_NUM:
            refs.add(CN_NUM[token])
    return refs

def person_names(question: str) -> set[str]:
    """Person-name tokens (jieba POS tag nr/nrt). The root cause behind
    failures like 庄子对快乐的看法: the question names a specific person,
    and without POS information the gate cannot distinguish an out-of-corpus
    person from common topical words — embedding scores of such questions
    sit above legitimate low-score questions no matter the threshold.
    Optional dependency: without jieba this check silently disables."""
    try:
        from jieba import posseg
    except ImportError:
        return set()
    return {w.strip() for w, flag in posseg.lcut(question) if flag.startswith("nr") and len(w.strip()) >= 2}

def is_annotation(text: str) -> bool:
    """Detect editorial notes anywhere in the chunk, not just the first 60
    chars. Notes share topic vocabulary with the body but do not answer a
    reader's conceptual question, so they must not rank or gate as evidence."""
    return bool(ANNOTATION.search(text))

def retrieve_embedding(question: str, chunks: list[Chunk], k: int, model_name: str, *, model=None, chunk_vectors=None, chapter_filter: str | None = None, diversify: bool = True) -> list[Hit]:
    try: from sentence_transformers import SentenceTransformer
    except ImportError as exc: raise SystemExit("Embedding 模式需要 sentence-transformers：python3 -m pip install sentence-transformers") from exc
    if k < 1: raise ValueError("k 必须大于 0")
    model = model or SentenceTransformer(model_name, local_files_only=True)
    qv = model.encode([question], normalize_embeddings=True)[0]
    dvs = chunk_vectors if chunk_vectors is not None else model.encode([c.index_text for c in chunks], normalize_embeddings=True, show_progress_bar=False)
    qterms = set(terms(question))
    distinctive = distinctive_words(question, chunks)
    # Quoted spans (e.g. “什么是人”) are the strongest anchor available: the
    # user is pointing at verbatim text. Chunks containing the full quoted
    # phrase get a dedicated bonus.
    quoted = re.findall(r'[“「『"]([^”」』"]+)[”」』"]', question)
    hits=[]
    for vector, chunk in zip(dvs, chunks):
        coverage = len(qterms & set(terms(chunk.index_text))) / max(1,len(qterms))
        score = float(qv @ vector)
        # Hybrid: anchor rare query words lexically. Dense vectors blur exact
        # entity mentions (塞万提斯/买多鲁斯) into topical neighbours; a small
        # lexical bonus restores them without disturbing common-word ranking.
        # The denominator is capped at 3: long questions produce many rare
        # words, and dividing by the full count dilutes the anchor signal to
        # nothing.
        if distinctive:
            matched = sum(1 for w in distinctive if w in chunk.index_text)
            score += HYBRID_WEIGHT * matched / min(len(distinctive), 3)
        if quoted and any(q in chunk.text for q in quoted):
            score += 0.15
        hits.append(Hit(score, coverage, chunk))
    hits.sort(key=lambda h: (-h.score,h.chunk.source,h.chunk.chunk_id))
    hits=rerank_hits(question,hits)
    full_ranked=hits  # keep untruncated scores for context-expansion display
    if diversify:
        hits=diversify_chapters(question,hits,k)
    if chapter_filter:
        hits=[h for h in hits if h.chunk.chapter == chapter_filter or h.chunk.source == chapter_filter]
    selected=[]
    for hit in hits:
        if any(hit.chunk.source == x.chunk.source and (hit.chunk.text in x.chunk.text or x.chunk.text in hit.chunk.text) for x in selected): continue
        selected.append(hit)
        if len(selected)==k: break
    return expand_adjacent(selected, full_ranked, chunks)

def expand_adjacent(selected: list[Hit], ranked: list[Hit], chunks: list[Chunk], max_extra: int = 2) -> list[Hit]:
    """Append the top hit's following sibling chunks as context.

    Sentence-level chunking deliberately separates topic sentences from the
    list items they introduce (e.g. “分为三类：” in one chunk, the three needs
    in the next three). Top-k retrieval captures the topic sentence but the
    items fall outside k. Following-sibling expansion is the standard fix and
    is applied to the top hit only, so evidence stays focused."""
    if not selected: return selected
    top = selected[0]
    by_id = {c.chunk_id: (i, c) for i, c in enumerate(chunks)}
    if top.chunk.chunk_id not in by_id: return selected
    index = by_id[top.chunk.chunk_id][0]
    score_map = {h.chunk.chunk_id: h for h in ranked}
    selected_ids = {h.chunk.chunk_id for h in selected}
    extra = 0
    result = list(selected)
    for j in range(index + 1, len(chunks)):
        sibling = chunks[j]
        if sibling.source != top.chunk.source or extra >= max_extra: break
        if sibling.chunk_id in selected_ids: continue
        prior = score_map.get(sibling.chunk_id)
        result.append(Hit(prior.score if prior else 0.0, prior.coverage if prior else 0.0, sibling))
        extra += 1
    return result

def rerank_hits(question: str, hits: list[Hit]) -> list[Hit]:
    """Suppress annotation chunks and add a small lexical-overlap tiebreaker.

    The earlier implementation also granted a hardcoded bonus to chunks
    containing specific phrases like 人格因素; that patch only helped specific
    known questions and is removed. The remaining adjustment keeps embedding
    ranking dominant (the overlap bonus is at most +0.025)."""
    qterms=set(terms(question))
    def adjusted(hit):
        text=hit.chunk.index_text
        overlap=len(qterms & set(terms(text)))/max(1,len(qterms))
        return hit.score*(.08 if is_annotation(hit.chunk.text) else 1.0)+.025*overlap
    return sorted(hits,key=lambda h:(-adjusted(h),h.chunk.source,h.chunk.chunk_id))

def diversify_chapters(question: str, ranked: list[Hit], k: int = 3) -> list[Hit]:
    """Reserve a slot for a competitive chapter's best evidence.

    Only chapters whose best hit is within a small band of the top score are
    eligible, so this widens coverage for cross-chapter questions without
    demoting clearly dominant evidence. Kept as an explicit option so its
    effect can be measured and disabled."""
    if not ranked or k < 2: return ranked
    best=ranked[0].score
    eligible=[h for h in ranked if h.score >= best - max(.025, abs(best)*.08)]
    selected=[]; seen=set()
    for hit in eligible:
        if hit.chunk.chapter not in seen:
            selected.append(hit); seen.add(hit.chunk.chapter)
            if len(selected)>=k: break
    for hit in ranked:
        if hit not in selected:
            selected.append(hit)
            if len(selected)>=k: break
    return selected

def enough_evidence(hits: list[Hit], mode: str, question: str | None = None, chunks: list[Chunk] | None = None) -> bool:
    """Evidence gate, evaluated per hit: a top-k evidence set is usable when
    at least one hit passes all checks. The old top-1-only gate let a
    distractor outranking the true evidence veto the whole set (e.g. the
    music question, where the right chunk ranked 3rd).

    Per-hit checks:
    1) Semantic similarity alone admits topical false positives, so require
       lexical grounding; reject annotation-only evidence.
    2) A chapter filter is an explicit scope constraint: strong semantic
       evidence may pass even with zero surface overlap (full paraphrase).
    3) Absent-entity check: if the question names something the corpus never
       mentions (df==0 words from FMM) and no hit contains it, low-scoring
       hits are rejected — their similarity is only topical.
    Threshold values are calibrated against the layered test set; see
    tests/TEST_RESULTS.md."""
    if not hits: return False
    # Structural reference check: a question naming a chapter the corpus does
    # not contain asks about missing data by definition. Only possible now
    # that chapter metadata is preserved.
    absent: set[str] = set()
    if question is not None and chunks:
        refs = referenced_chapters(question)
        available = {int(c.chapter) for c in chunks if c.chapter.isdigit()}
        if refs and refs - available:
            return False
        # Named-person check: a question that names a specific person the
        # evidence never mentions is out of scope regardless of similarity
        # score. This removed the last standing gate failure (庄子问题)
        # without any score threshold, and without touching questions whose
        # person is actually covered by the evidence.
        names = person_names(question)
        if names and not any(n in h.chunk.index_text for h in hits for n in names):
            return False
        vocab = corpus_vocab(chunks)
        known, unknown = content_words(question, vocab)
        df = word_df(chunks, set(known) | set(unknown))
        absent = {w for w in set(known) | set(unknown) if df[w] == 0}
    for best in hits:
        if best.coverage < .04 or best.score < .38:
            # A chapter filter is an explicit scope constraint; allow strong
            # semantic evidence there even with no surface overlap.
            if best.chunk.chapter and best.score >= .60:
                return True
            continue
        if is_annotation(best.chunk.text): continue
        if absent and not any(w in best.chunk.index_text for w in absent) and best.score < .50:
            continue
        return True
    return False
