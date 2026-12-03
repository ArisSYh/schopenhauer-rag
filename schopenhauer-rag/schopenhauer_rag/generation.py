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

def build_prompt(question: str, hits: list[Hit]) -> str:
    entries=[]
    example_id=None
    for i,h in enumerate(hits,1):
        location="｜".join(t for t in (f"章节：{h.chunk.chapter_title}" if h.chunk.chapter_title else "", f"小节：{h.chunk.section}" if h.chunk.section else "") if t)
        ref=f"{h.chunk.source}#{h.chunk.chunk_id}"
        if example_id is None: example_id=ref
        # Chapter/section titles travel with each evidence entry: titles are
        # metadata in the index, but the model must see them — otherwise
        # section-heading keywords (钟摆) are invisible at generation time.
        label = location or "正文"
        entries.append(f"[{i}] [{ref}]（{label}）\n{h.chunk.text}")
    evidence="\n\n".join(entries)
    # Rules are grouped so the model can tell "what to do" from "when to say
    # so". The gap clause is deliberately conditional: the earlier wording
    # ("evidence only covers part → state the gap") read as a standing
    # instruction and made the model append a gap sentence even to fully
    # covered answers. Now a gap statement is required only when the question
    # asks for something the evidence does not contain, and forbidden
    # otherwise.
    return f"""你是《人生的智慧》前三章的文本问答助手。请仅依据下列证据回答，不得用常识或书中其他部分补足。

回答要求：
1. 先直接回答问题，再作解释。不要复述题目，不要添加与问题无关的内容。
2. 每个关键论断必须在同一句或紧邻句末标注证据编号，例如 [{example_id}]。
3. 编号必须逐字复制证据条目中给出的编号；每次只引用一个编号，禁止区间写法（如 001-004），禁止拼接不同条目的文件名与编号，禁止引用证据列表之外的编号。
4. 明确区分作者正文与注释（叔本华注、译者注等）；注释不能作为作者观点的证据。
5. 不要以"缺口""证据没有提及"等套话收尾。证据已覆盖问题所问的内容时，不得声明缺口。
   但若问题由多个子问题组成（例如同时问"成因"和"治疗方法"），而证据只覆盖其中一部分，必须明确指出未覆盖的是哪一个子问题，并只回答被覆盖的部分。
6. 证据完全不足以回答时，直接说明无法从书中找到依据，不要猜测。

问题：{question}

证据：
{evidence}"""

def ask_ollama(prompt: str, model_name: str, host: str) -> str:
    # temperature=0: evaluation requires reproducible decoding; sampling noise
    # otherwise makes pass/fail fluctuate run to run and improvements
    # unverifiable.
    payload=json.dumps({"model":model_name,"prompt":prompt,"stream":False,"options":{"temperature":0}}).encode()
    req=urllib.request.Request(host.rstrip("/")+"/api/generate",data=payload,headers={"Content-Type":"application/json"},method="POST")
    try:
        with urllib.request.urlopen(req,timeout=120) as response: result=json.loads(response.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise SystemExit(f"无法连接 Ollama 或读取响应，请检查服务地址与模型名：{exc}") from exc
    answer=result.get("response","").strip()
    if not answer: raise SystemExit("Ollama 返回了空回答")
    return answer

def ask_with_citation_check(prompt: str, model_name: str, host: str, hits: list[Hit], *, retries: int = 1) -> tuple[str, CitationCheck, CitationCheck]:
    """Generate an answer and validate its citations; retry with an explicit
    correction when a citation does not resolve.

    Returns (final_answer, final_check, first_check). `first_check` reports
    the un-retried attempt so evaluation can tell a clean pass from one that
    depended on the retry. When the final check still fails the caller gets
    valid=False and decides how to surface it; the raw answer is never
    silently presented as verified."""
    answer = ask_ollama(prompt, model_name, host)
    first = check = check_citations(answer, hits)
    for _ in range(retries):
        if check.valid: break
        allowed = "、".join(f"{h.chunk.source}#{h.chunk.chunk_id}" for h in hits)
        bad = "、".join(check.unknown) or "（没有任何引用）"
        answer = ask_ollama(
            f"{prompt}\n\n你上一次的回答引用了证据列表中不存在的编号（{bad}），或者没有给出任何引用。"
            f"请重新回答，只能引用下列编号之一：{allowed}。", model_name, host)
        check = check_citations(answer, hits)
    return answer, check, first
