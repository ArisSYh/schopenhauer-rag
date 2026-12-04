from __future__ import annotations
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from .retrieval import Hit

# Citation variants a model actually emits for one evidence chunk:
#   02_什么是人格.txt#02_什么是人格:016   canonical
#   03_人能拥有什么.txt#007               file + number
#   02_什么是人格:016                      stem + number
#   [2]                                    positional index in the evidence list
# A bracketed token is only treated as a citation when it carries a chunk
# number; ordinary bracketed words like [注] must not trip the checker.
CITATION_RE = re.compile(r"\[([^\[\]]+)\]")
CHUNK_NUM_RE = re.compile(r"^(?:.*[#:])?(\d{2,})$")
CITATION_HINT = re.compile(r"[#:]|\d{2,}")
# A number followed by a connector is a range (001-004), which the prompt
# forbids; it must not be silently accepted as a citation of its endpoints.
RANGE_RE = re.compile(r"\d\s*[-–—~～至]\s*\d")

@dataclass(frozen=True)
class CitationCheck:
    """Result of checking an answer's citations against the evidence list."""
    valid: bool                 # every citation resolves to a provided chunk
    cited: tuple[str, ...]      # canonical chunk ids actually cited (deduplicated, in order)
    unknown: tuple[str, ...]    # raw tokens that look like citations but resolve to nothing

def _stems(token: str) -> list[str]:
    """File stems mentioned in a citation token.
    '02_什么是人格.txt#03_人能拥有什么:018' -> ['02_什么是人格', '03_人能拥有什么']"""
    stems = []
    for part in re.split(r"[#:]", token):
        m = re.match(r"^\s*(.+?)\s*(?:\.txt)?\s*$", part)
        if m and not m.group(1).strip().isdigit():
            stems.append(m.group(1).strip())
    return stems

def check_citations(answer: str, hits: list[Hit]) -> CitationCheck:
    """Verify that every citation in `answer` points at a chunk that was
    actually supplied as evidence.

    A token is accepted only when (a) it carries a chunk number belonging to
    a provided chunk AND (b) every file stem it mentions matches that chunk's
    source or id. Rule (b) rejects stitched references such as
    `02_什么是人格.txt#03_人能拥有什么:018`, where file name and number come
    from two different chunks. Ranges (016-019) are rejected outright.

    An answer with no citation at all is reported as invalid (cited empty);
    the caller decides whether that is acceptable."""
    by_number: dict[str, list[Hit]] = {}
    for h in hits:
        by_number.setdefault(h.chunk.chunk_id.rsplit(":", 1)[-1], []).append(h)
    cited: list[str] = []
    unknown: list[str] = []
    for raw in CITATION_RE.findall(answer):
        token = raw.strip()
        if not CITATION_HINT.search(token):
            continue  # ordinary bracketed word such as [注]
        if RANGE_RE.search(token):
            unknown.append(raw); continue
        m = CHUNK_NUM_RE.match(token)
        if not m:
            unknown.append(raw); continue
        stems = _stems(token)
        ok = [h for h in by_number.get(m.group(1), []) if all(
            s == h.chunk.source[:-4] or h.chunk.chunk_id.startswith(s + ":") for s in stems)]
        if not ok:
            unknown.append(raw)
        elif ok[0].chunk.chunk_id not in cited:
            cited.append(ok[0].chunk.chunk_id)
    return CitationCheck(valid=(bool(cited) and not unknown), cited=tuple(cited), unknown=tuple(unknown))

def _entry(chunk) -> str:
    location="｜".join(t for t in (f"章节：{chunk.chapter_title}" if chunk.chapter_title else "", f"小节：{chunk.section}" if chunk.section else "") if t)
    # Chapter/section titles travel with each evidence entry: titles are
    # metadata in the index, but the model must see them — otherwise
    # section-heading keywords (钟摆) are invisible at generation time.
    #
    # Only the real chunk id is bracketed. An extra positional prefix
    # ([1], [2], ...) gives the model a second numbering system to copy, and
    # in the 164-entry full-context prompt it cited those positions instead
    # of chunk ids, which no citation check can resolve.
    return f"[{chunk.source}#{chunk.chunk_id}]（{location or '正文'}）\n{chunk.text}"

def _rules(example_id: str, coverage_note: str = "") -> str:
    """The instruction block, byte-identical for both context strategies.
    Split out so the evidence/answer part can be laid out in a different
    order without the two prompts drifting apart in wording."""
    return f"""你是《人生的智慧》前三章的文本问答助手。请仅依据下列证据回答，不得用常识或书中其他部分补足。

回答要求：
1. 先直接回答问题，再作解释。不要复述题目，不要添加与问题无关的内容。
2. 每个关键论断必须在同一句或紧邻句末标注证据编号，例如 [{example_id}]。
3. 编号必须逐字复制证据条目中给出的编号；每次只引用一个编号，禁止区间写法（如 001-004），禁止拼接不同条目的文件名与编号，禁止引用证据列表之外的编号。
4. 明确区分作者正文与注释（叔本华注、译者注等）；注释不能作为作者观点的证据。
5. 不要以"缺口""证据没有提及"等套话收尾。证据已覆盖问题所问的内容时，不得声明缺口。
   但若问题由多个子问题组成（例如同时问"成因"和"治疗方法"），而证据只覆盖其中一部分，必须明确指出未覆盖的是哪一个子问题，并只回答被覆盖的部分。
6. 证据完全不足以回答时，直接说明无法从书中找到依据，不要猜测。{coverage_note}"""

def _prompt(question: str, evidence: str, example_id: str, coverage_note: str = "") -> str:
    """Production layout: question before evidence. The output of this
    function is the retrieval prompt, unchanged byte for byte."""
    return f"""{_rules(example_id, coverage_note)}

问题：{question}

证据：
{evidence}"""

def _prompt_evidence_first(question: str, evidence: str, example_id: str, coverage_note: str = "") -> str:
    """Same instructions, evidence before question.

    Only the full-context baseline uses this. Ollama reuses the KV cache of a
    shared token prefix, and the 24 evaluation questions all share the same
    164-chunk evidence block; putting the question last means that block is
    a stable prefix and gets prefilled once instead of once per question.
    With the question first, every question resets the prefix and the same
    ~19k tokens are prefilled 24 times."""
    return f"""{_rules(example_id, coverage_note)}

证据：
{evidence}

问题：{question}"""

def build_prompt(question: str, hits: list[Hit]) -> str:
    entries=[_entry(h.chunk) for h in hits]
    return _prompt(question,"\n\n".join(entries),f"{hits[0].chunk.source}#{hits[0].chunk.chunk_id}" if hits else "（编号）")

def build_full_context_prompt(question: str, chunks: list) -> str:
    """Baseline: every chunk in the corpus, no retrieval, no gate.

    Included so the project can answer the only question that justifies a
    retrieval pipeline at this corpus size — 22.7k characters fit inside one
    32k-context window, so retrieval has to buy either token savings or
    accuracy. The instructions are word-for-word identical to build_prompt;
    two things differ, both documented: the evidence block, the coverage
    note, and the layout (evidence before question, for prefix-cache reuse)."""
    entries=[_entry(c) for c in chunks]
    note=("\n7. 本次提供全书全部段落（共 %d 条），请自行判断哪些与问题相关；不相干的段落不得引用。" % len(chunks))
    return _prompt_evidence_first(question,"\n\n".join(entries),f"{chunks[0].source}#{chunks[0].chunk_id}" if chunks else "（编号）",note)
def ask_ollama(prompt: str, model_name: str, host: str, *, num_ctx: int | None = None, stats: dict | None = None) -> str:
    # temperature=0: evaluation requires reproducible decoding; sampling noise
    # otherwise makes pass/fail fluctuate run to run and improvements
    # unverifiable.
    options={"temperature":0}
    # Full-context prompts exceed Ollama's default window; without an explicit
    # num_ctx the server silently truncates the head of the prompt and the
    # comparison would measure truncation, not context strategy.
    if num_ctx: options["num_ctx"]=num_ctx
    payload=json.dumps({"model":model_name,"prompt":prompt,"stream":False,"options":options}).encode()
    req=urllib.request.Request(host.rstrip("/")+"/api/generate",data=payload,headers={"Content-Type":"application/json"},method="POST")
    try:
        with urllib.request.urlopen(req,timeout=600) as response: result=json.loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise SystemExit(f"无法连接 Ollama 或读取响应，请检查服务地址与模型名：{exc}") from exc
    answer=result.get("response","").strip()
    if stats is not None:
        # Server-side tokenizer counts, not estimates: chars/2 would hide the
        # exact quantity this comparison is about.
        stats.update(prompt_tokens=result.get("prompt_eval_count",0),
                     answer_tokens=result.get("eval_count",0),
                     prompt_ns=result.get("prompt_eval_duration",0),
                     answer_ns=result.get("eval_duration",0))
    if not answer: raise SystemExit("Ollama 返回了空回答")
    return answer

def ask_with_citation_check(prompt: str, model_name: str, host: str, hits: list[Hit], *, retries: int = 1,
                            num_ctx: int | None = None, stats: dict | None = None) -> tuple[str, CitationCheck, CitationCheck]:
    """Generate an answer and validate its citations; retry with an explicit
    correction when a citation does not resolve.

    Returns (final_answer, final_check, first_check). `first_check` reports
    the un-retried attempt so evaluation can tell a clean pass from one that
    depended on the retry. When the final check still fails the caller gets
    valid=False and decides how to surface it; the raw answer is never
    silently presented as verified.

    `stats` accumulates token counts across every attempt, so a retried
    answer is charged for the tokens it actually cost."""
    one: dict = {}
    def _ask(p: str) -> str:
        one.clear()
        out = ask_ollama(p, model_name, host, num_ctx=num_ctx, stats=one)
        if stats is not None:
            for k, v in one.items(): stats[k] = stats.get(k, 0) + v
        return out
    answer = _ask(prompt)
    first = check = check_citations(answer, hits)
    for _ in range(retries):
        if check.valid: break
        allowed = "、".join(f"{h.chunk.source}#{h.chunk.chunk_id}" for h in hits)
        bad = "、".join(check.unknown) or "（没有任何引用）"
        answer = _ask(
            f"{prompt}\n\n你上一次的回答引用了证据列表中不存在的编号（{bad}），或者没有给出任何引用。"
            f"请重新回答，只能引用下列编号之一：{allowed}。")
        check = check_citations(answer, hits)
    return answer, check, first
