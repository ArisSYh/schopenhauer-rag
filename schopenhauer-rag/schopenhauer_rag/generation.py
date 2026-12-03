from __future__ import annotations
import json
import urllib.error
import urllib.request
from .retrieval import Hit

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
    return f"""你是《人生的智慧》前三章的文本问答助手。仅依据下列证据回答，不得用常识补足书中观点。先直接回答，再解释；每个关键论断必须在同一句或紧邻句末标注证据编号，编号必须与证据列表完全一致，例如 [{example_id}]；禁止使用区间写法（如 001-004），每次引用一个编号。引用编号必须逐字复制证据条目标题中的完整编号，禁止拼接不同条目的文件名与编号，禁止引用未出现在证据列表中的编号。引用必须来自下方证据，不能编造页码或来源。明确区分作者正文与注释。证据只能覆盖问题的一部分时，只回答被覆盖的部分，并明确说明缺口在哪里，禁止推测未覆盖的内容。证据完全不足时说明缺口，不猜测。\n\n问题：{question}\n\n证据：\n{evidence}"""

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

