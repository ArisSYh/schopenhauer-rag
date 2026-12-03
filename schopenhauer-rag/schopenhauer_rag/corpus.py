from __future__ import annotations
import re
import hashlib
from dataclasses import dataclass
from pathlib import Path

CJK = "\u4e00-\u9fff"
# Sentence-ending punctuation used to align chunk boundaries with sentences.
SENTENCE_END = "。！？；!?;"
# Chapter heading like "第一章 生命的划分" at the top of each source file.
CHAPTER_HEADING = re.compile(r"^第[一二三四五六七八九十百0-9]+章\s*(.*)$")
# A standalone short line is a section heading only when it does not end (or
# contain) punctuation that marks quote-introducing body text (：，、) or
# ordinary sentence terminators. Examples in the corpus: "自杀的诱惑",
# "性格决定看法，看法左右情绪".
SECTION_HEADING_MAX = 30
NON_HEADING_PUNCT = "。！？；：，、!?;:,、"

@dataclass(frozen=True)
class Chunk:
    source: str
    chunk_id: str
    text: str
    chapter: str = ""
    chapter_title: str = ""
    section: str = ""
    paragraph_id: int = 0
    start_char: int = 0
    end_char: int = 0
    document_version: str = ""
    access_groups: tuple[str, ...] = ("public",)

    @property
    def index_text(self) -> str:
        """Representation actually embedded and lexically indexed.

        Headings are kept as metadata (never shown as evidence), but their
        words must stay searchable: a question like “钟摆比喻” refers to a
        section title, and after heading extraction no body chunk contains
        钟摆. Prefixing titles here (contextual chunk representation) keeps
        heading vocabulary in the index while chunk.text stays clean for
        citation display."""
        prefix = " / ".join(t for t in (self.chapter_title, self.section) if t)
        return f"{prefix}\n{self.text}" if prefix else self.text

@dataclass(frozen=True)
class Hit:
    score: float
    coverage: float
    chunk: Chunk

def normalize_paragraph(text: str) -> str:
    """Collapse whitespace without destroying intra-paragraph spacing.

    English words and numbers need their single spaces; line breaks inside a
    paragraph should not merge neighbouring Latin tokens, nor introduce spaces
    between Chinese characters.
    """
    collapsed = re.sub(r"\s+", " ", text).strip()
    return re.sub(f"(?<=[{CJK}]) (?=[{CJK}])", "", collapsed)

def split_sentences(paragraph: str) -> list[tuple[int, str]]:
    """Split a paragraph into (offset, sentence) pairs at CJK/Latin sentence
    terminators. Offsets are into the normalized paragraph so citations can
    point back to a precise character range."""
    pieces: list[tuple[int, str]] = []
    start = 0
    for match in re.finditer(f"[{SENTENCE_END}]", paragraph):
        end = match.end()
        piece = paragraph[start:end]
        if piece.strip():
            pieces.append((start, piece))
        start = end
    tail = paragraph[start:]
    if tail.strip():
        pieces.append((start, tail))
    return pieces

def chunk_paragraph(paragraph: str, max_chars: int, overlap: int) -> list[tuple[int, int, str]]:
    """Greedily pack whole sentences into chunks of at most max_chars.

    Overlap is applied by re-including trailing sentences from the previous
    chunk within an overlap-char budget, so context never cuts a sentence in
    half. A single sentence longer than max_chars is hard-split with character
    overlap as a last resort (no such sentence exists in the current corpus,
    but the fallback keeps the function total for future documents).
    """
    sentences = split_sentences(paragraph)
    chunks: list[tuple[int, int, str]] = []
    current: list[tuple[int, str]] = []
    cursor = 0  # start offset of the first sentence not yet consumed
    def flush() -> None:
        nonlocal current, cursor
        if not current: return
        start = current[0][0]
        end = current[-1][0] + len(current[-1][1])
        chunks.append((start, end, "".join(s for _, s in current)))
        # Carry trailing sentences into the next chunk within overlap budget.
        carry: list[tuple[int, str]] = []
        budget = overlap
        for entry in reversed(current):
            if len(entry[1]) <= budget:
                carry.insert(0, entry)
                budget -= len(entry[1])
            else:
                break
        cursor = current[-1][0] + len(current[-1][1])
        current = carry
    for offset, sentence in sentences:
        if len(sentence) > max_chars:
            flush()
            step = max(1, max_chars - overlap)
            for i in range(0, len(sentence), step):
                piece = sentence[i:i + max_chars]
                chunks.append((offset + i, offset + min(len(sentence), i + max_chars), piece))
            cursor = offset + len(sentence)
            current = []
            continue
        if offset < cursor:  # already carried over from previous chunk
            continue
        size = sum(len(s) for _, s in current)
        if current and size + len(sentence) > max_chars:
            flush()
            if offset < cursor:  # sentence overlapped into carry range
                continue
            size = sum(len(s) for _, s in current)
            if size + len(sentence) > max_chars:  # carry alone exceeds budget
                current = []
        current.append((offset, sentence))
    flush()
    # Drop chunks fully contained in an earlier chunk (pure overlap residue).
    result: list[tuple[int, int, str]] = []
    for entry in chunks:
        if any(entry[0] >= prev[0] and entry[1] <= prev[1] for prev in result):
            continue
        result.append(entry)
    return result

def is_section_heading(paragraph: str) -> bool:
    """Detect standalone section-heading lines inside a chapter.

    A heading is short, does not end with sentence or quote-introducing
    punctuation (：/，), and contains no colon at all. Body lines that merely
    introduce a quotation always end with ：or ，, which keeps them indexed
    as content instead of being swallowed as metadata."""
    if len(paragraph) > SECTION_HEADING_MAX:
        return False
    if paragraph[-1] in NON_HEADING_PUNCT:
        return False
    if "：" in paragraph or ":" in paragraph:
        return False
    return True

def load_chunks(path: Path, max_chars: int = 520, overlap: int = 90, *, chapter_filter: str | None = None, allowed_groups: set[str] | None = None) -> list[Chunk]:
    files = sorted(path.glob("*.txt")) if path.is_dir() else ([path] if path.is_file() else [])
    if not files:
        raise SystemExit(f"没有找到文本语料：{path}")
    chunks: list[Chunk] = []
    skipped_empty: list[str] = []
    for file in files:
        raw = file.read_text(encoding="utf-8-sig")
        version = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        lines = raw.splitlines()
        chapter_title = ""
        body_lines: list[str] = []
        for line in lines:
            heading = CHAPTER_HEADING.match(line.strip())
            if heading and not chapter_title and not body_lines:
                chapter_title = heading.group(1).strip()
                continue
            body_lines.append(line)
        paragraphs = [normalize_paragraph(p) for p in re.split(r"\n+", "\n".join(body_lines)) if p.strip()]
        if not paragraphs:
            skipped_empty.append(file.name)
            continue
        index = 0
        chapter = file.stem.split("_", 1)[0]
        section = ""
        body_paragraph_id = 0
        for paragraph in paragraphs:
            if is_section_heading(paragraph):
                # Attach the heading as metadata to following chunks instead of
                # indexing a content-free one-line chunk.
                section = paragraph
                continue
            body_paragraph_id += 1
            for start, end, text in chunk_paragraph(paragraph, max_chars, overlap):
                index += 1
                chunks.append(Chunk(file.name, f"{file.stem}:{index:03d}", text, chapter, chapter_title, section, body_paragraph_id, start, end, version))
    if skipped_empty:
        raise SystemExit(f"以下语料文件没有可用正文段落：{', '.join(skipped_empty)}")
    if not chunks:
        raise SystemExit(f"语料为空：{path}")
    if chapter_filter:
        chunks = [c for c in chunks if c.chapter == chapter_filter or c.source == chapter_filter]
        if not chunks: raise SystemExit(f"章节过滤后没有文本块：{chapter_filter}")
    if allowed_groups is not None:
        chunks = [c for c in chunks if set(c.access_groups).intersection(allowed_groups)]
        if not chunks: raise SystemExit("权限过滤后没有可访问文本块")
    return chunks
