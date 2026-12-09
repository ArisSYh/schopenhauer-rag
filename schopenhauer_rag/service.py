"""Optional FastAPI service: POST /ask + a single-page evidence viewer.

The service layer is deliberately thin: it reuses the exact same pipeline as
the CLI (retrieve -> gate -> prompt -> generate-with-citation-check) and adds
nothing but an HTTP boundary and a page that makes the evidence traceable for
a non-technical reader. Optional dependency: `requirements-serve.txt`.
"""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path

from .corpus import load_chunks
from .retrieval import retrieve_embedding, enough_evidence
from .generation import build_prompt, ask_with_citation_check
from .index_store import load_or_build

ROOT = Path(__file__).resolve().parent.parent


def _load_state(data: str, model: str, index: str, chapter: str | None) -> dict:
    chunks = load_chunks(ROOT / data, chapter_filter=chapter)
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(model, local_files_only=True)
    vectors, index_status = load_or_build(ROOT / index, chunks, st_model, model)
    return {"chunks": chunks, "model": st_model, "vectors": vectors,
            "index_status": index_status}


def _hit_payload(h, cited):
    return {"ref": f"{h.chunk.source}#{h.chunk.chunk_id}",
            "chunk_id": h.chunk.chunk_id,
            "source": h.chunk.source,
            "chapter": h.chunk.chapter,
            "section": h.chunk.section or "",
            "score": round(h.score, 3),
            "coverage": round(h.coverage, 3),
            "text": h.chunk.text,
            "cited": cited}


def _retrieve(question, k, model, index, data, chapter, state):
    hits = retrieve_embedding(question, state["chunks"], k, model,
                              model=state["model"], chunk_vectors=state["vectors"],
                              chapter_filter=chapter)
    refused = not enough_evidence(hits, "embedding", question=question,
                                  chunks=state["chunks"])
    return refused, hits


def retrieve_only(question: str, *, data: str = "data", k: int = 3,
                  model: str = "BAAI/bge-small-zh-v1.5",
                  index: str = ".rag_index/chunks.npz", chapter: str | None = None,
                  _state: dict | None = None) -> dict:
    """Retrieval + gate only — powers the UI's staged progress (step 1)."""
    state = _state or _load_state(data, model, index, chapter)
    refused, hits = _retrieve(question, k, model, index, data, chapter, state)
    return {"refused": refused,
            "reason": "证据不足：当前收录文本中没有足够依据回答。" if refused else None,
            "hits": [_hit_payload(h, False) for h in hits]}


def answer_question(question: str, *, data: str = "data", k: int = 3,
                    model: str = "BAAI/bge-small-zh-v1.5",
                    index: str = ".rag_index/chunks.npz",
                    ollama_model: str = "qwen2.5:14b",
                    ollama_host: str = "http://localhost:11434",
                    chapter: str | None = None,
                    _state: dict | None = None, _generate=None) -> dict:
    """Run the production pipeline for one question.

    Returns a JSON-serializable dict. Refusals are a first-class result, not
    an error: the caller renders them as an honest answer.
    """
    state = _state or _load_state(data, model, index, chapter)
    generate = _generate or ask_with_citation_check
    refused, hits = _retrieve(question, k, model, index, data, chapter, state)
    if refused:
        return {"refused": True, "answer": None, "citation_check": None,
                "reason": "证据不足：当前收录文本中没有足够依据回答。",
                "hits": [_hit_payload(h, False) for h in hits]}

    prompt = build_prompt(question, hits)
    answer, check, first = generate(prompt, ollama_model, ollama_host, hits)
    cited = set(check.cited)
    return {"refused": False, "answer": answer,
            "citation_check": {"valid": check.valid,
                               "cited": list(check.cited),
                               "unknown": list(check.unknown),
                               "retried": bool(first is not None and not first.valid)},
            "reason": None,
            "hits": [_hit_payload(h, h.chunk.chunk_id in cited) for h in hits]}


PAGE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>《人生的智慧》问答</title>
<link rel="icon" type="image/svg+xml" href="/icon.svg">
<style>
 body{font-family:-apple-system,"PingFang SC",sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#222}
 /* Hero mode: the whole panel is vertically centered as the page focus. */
 body.hero{min-height:100vh;display:flex;flex-direction:column;justify-content:center;margin-top:0;margin-bottom:0}
 #panel{width:100%}
 body.hero h1{font-size:1.55rem}
 body.hero form{margin:1.8rem 0}
 body.hero input{padding:.85rem;font-size:1.05rem}
 h1{transition:font-size .5s ease}
 form{transition:margin .5s ease}
 input{transition:padding .5s ease,font-size .5s ease}
 header{display:flex;align-items:center;gap:.8rem;margin-bottom:1rem}
 header img{width:44px;height:44px}
 h1{font-size:1.25rem;margin:0}
 .tagline{color:#777;font-size:.85rem;margin:.15rem 0 0}
 form{display:flex;gap:.5rem;margin:1.2rem 0}
 input{flex:1;padding:.6rem;border:1px solid #ccc;border-radius:6px;font-size:1rem}
 button{padding:.6rem 1.2rem;border:0;border-radius:6px;background:#222;color:#fff;font-size:1rem;cursor:pointer}
 #status{margin:.5rem 0;color:#666;font-size:.9rem;min-height:1.4em}
 .spin{width:14px;height:14px;border:2px solid #d5d5d5;border-top-color:#222;border-radius:50%;
       animation:rot .8s linear infinite;display:inline-block;vertical-align:-2px;margin-right:.5em}
 @keyframes rot{to{transform:rotate(360deg)}}
 #steps{margin:.6rem 0;overflow:hidden}
 .step{display:flex;align-items:center;gap:.5em;color:#9a9a9a;font-size:.9rem;padding:.18em 0;
       max-height:2.2em;opacity:1;transition:max-height .45s ease,opacity .45s ease,padding .45s ease}
 .step i{width:12px;height:12px;border-radius:50%;border:2px solid #d5d5d5;flex:none}
 .step.active{color:#222}
 .step.active i{border-top-color:#222;animation:rot .8s linear infinite}
 .step.done{color:#1a7f37;max-height:0;opacity:0;padding:0}
 .step.done i{border-color:#1a7f37;background:#1a7f37;animation:none}
 .step.skip{color:#c9c9c9;max-height:0;opacity:0;padding:0}
 .banner{padding:.7rem 1rem;border-radius:6px;margin:1rem 0;font-size:.95rem}
 .ok{background:#e8f6ec;color:#1a7f37;border:1px solid #b6e2c3}
 .bad{background:#fdeeee;color:#b42318;border:1px solid #f3c2c2}
 .refuse{background:#fff7e6;color:#92600b;border:1px solid #f0d9a8}
 .ans{background:#f4fbf6;border-left:3px solid #1a7f37;border-radius:0 10px 10px 0;
      padding:1rem 1.25rem;margin:1rem 0 1.2rem;font-size:1rem;line-height:1.95;color:#2a2a2a}
 .ans strong.lead{font-size:1.08rem;color:#181818}
 .src-title{font-size:.82rem;color:#a8a8a8;margin:1rem 0 .3rem}
 .cite{color:#1a7f37;font-size:.78em;background:#eef7f0;padding:.05em .35em;border-radius:4px;word-break:break-all}
 .hit{border:1px solid #e2e2e2;border-radius:8px;padding:.8rem 1rem;margin:.6rem 0;font-size:.92rem}
 .hit.cited{border-color:#1a7f37;background:#f4fbf6}
 .meta{color:#888;font-size:.8rem;margin-bottom:.3rem}
</style>
</head>
<body class="hero">
<div id="panel">
<header>
  <img src="/icon.svg" alt="钟摆与沙漏">
  <div><h1>叔本华《人生的智慧》前三章 · 有据可查的问答</h1>
  <p class="tagline">只依据书本回答；每个论断标注出处，引用经过程序校验</p></div>
</header>
<form id="f"><input id="q" placeholder="例如：叔本华用钟摆比喻说明什么？" autofocus><button>提问</button></form>
<div id="steps"></div>
<div id="out"></div>
</div>
<script>
const esc = s => { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; };
// Citation tokens look like [file.txt#stem:017] / [stem:017] / [file#017].
const CITE = /\\[[^\\]]*(?:#\\d|:\\d{2,})[^\\]]*\\]/g;
const badged = s => esc(s).replace(CITE, m => '<span class="cite">' + m + '</span>');
function splitConclusion(text) {
  // The prompt asks the model to answer directly first, then explain. Take the
  // first sentence (extending over any citation attached to it) as conclusion.
  const m = text.match(/^[^。！？]*[。！？]/);
  if (!m) return [text, ''];
  let end = m[0].length;
  const tail = text.slice(end).match(/^\\s*(\\[[^\\]]*\\])/);
  if (tail) end += tail[0].length;
  return [text.slice(0, end), text.slice(end).trim()];
}
const stepsEl = document.getElementById('steps'), out = document.getElementById('out');
// FLIP: record the hero (centered) position, switch to normal top layout, then
// invert with transform and play the transition to 0. Transform-only = compositor
// thread, no layout thrash, so the move is smooth.
function settleFromHero() {
  const panel = document.getElementById('panel');
  const first = panel.getBoundingClientRect();
  document.body.classList.remove('hero');
  const dy = first.top - panel.getBoundingClientRect().top;
  if (!dy) return;
  panel.style.transition = 'none';
  panel.style.transform = 'translateY(' + dy + 'px)';
  requestAnimationFrame(() => requestAnimationFrame(() => {
    panel.style.transition = 'transform .6s cubic-bezier(.22,.9,.28,1)';
    panel.style.transform = 'translateY(0)';
    setTimeout(() => { panel.style.transition = ''; panel.style.transform = ''; }, 700);
  }));
}
const STEP_NAMES = ['检索证据', '生成回答', '校验引用'];
const showSteps = () => {
  stepsEl.innerHTML = STEP_NAMES.map(n => '<div class="step"><i></i><span>' + n + '</span></div>').join('');
  setStep(0);
};
// Step < n is done (collapses upward), step n is active, the rest are pending.
const setStep = n => { [...stepsEl.children].forEach((el, i) => {
  el.className = 'step' + (i < n ? ' done' : i === n ? ' active' : ''); }); };
const skipSteps = from => { [...stepsEl.children].forEach((el, i) => {
  if (i >= from) el.className = 'step skip'; }); };
const hideSteps = () => { setTimeout(() => { stepsEl.innerHTML = ''; }, 650); };
const hitsHtml = d => '<div class="src-title">检索依据 · 绿色为答案实际引用</div>' +
  d.hits.map(h => '<div class="hit' + (h.cited ? ' cited' : '') + '"><div class="meta">' +
    esc(h.ref) + ' ｜ 章节 ' + esc(h.chapter) + (h.section ? ' ｜ ' + esc(h.section) : '') +
    ' ｜ 得分 ' + h.score + ' ｜ 覆盖 ' + Math.round(h.coverage * 100) + '%</div>' +
    esc(h.text) + '</div>').join('');
function renderRefusal(d) {
  out.innerHTML = '<div class="banner refuse">＋ ' + esc(d.reason) + '</div>' + hitsHtml(d);
}
function renderAnswer(d) {
  let banner = '';
  if (d.citation_check.valid)
    banner = '<div class="banner ok">✓ 引用校验通过：' + d.citation_check.cited.length + ' 个引用均指向下方检索证据' + (d.citation_check.retried ? '（经一次纠正重试）' : '') + '</div>';
  else
    banner = '<div class="banner bad">⚠ 引用未通过核验：' + esc(d.citation_check.unknown.join('、') || '回答缺少引用') + '。请对照下方证据阅读。</div>';
  const [concl, rest] = splitConclusion(d.answer);
  const bodyHtml = '<div class="ans"><strong class="lead">' + badged(concl) + '</strong>' +
    (rest ? ' ' + badged(rest) : '') + '</div>';
  out.innerHTML = banner + bodyHtml + hitsHtml(d);
}
document.getElementById('f').onsubmit = async e => {
  e.preventDefault();
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  if (document.body.classList.contains('hero')) settleFromHero();
  out.innerHTML = '';
  showSteps();
  try {
    // Step 1: retrieval + gate — real progress, not a fake timer.
    const rr = await fetch('/retrieve', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question: q})});
    const rd = await rr.json();
    if (rd.refused) {
      setStep(3);          // all steps collapse
      skipSteps(1);        // generation/verification never ran — mark skipped
      renderRefusal(rd);
      hideSteps();
      return;
    }
    setStep(1);
    // Step 2: generation (+ verification inside the same response).
    const r = await fetch('/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question: q})});
    const d = await r.json();
    setStep(2);
    setTimeout(() => { setStep(3); renderAnswer(d); hideSteps(); }, 500);
  } catch (err) {
    stepsEl.innerHTML = '<div class="banner bad">请求失败：' + esc(String(err)) + '</div>';
  }
};
</script>
</body>
</html>"""


def create_app(**config):
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse

    app = FastAPI(title="schopenhauer-rag",
                  description="Grounded Q&A over The Wisdom of Life (ch.1-3)")
    app.state.rag_config = config
    app.state.rag_state = None

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/icon.svg")
    def icon():
        from fastapi.responses import FileResponse
        return FileResponse(Path(__file__).resolve().parent / "static" / "icon.svg",
                              media_type="image/svg+xml")

    @app.post("/ask")
    def ask(payload: dict):
        # `dict` body keeps fastapi/pydantic out of the module import path
        # (service deps are optional); validation here is three lines anyway.
        question = str(payload.get("question") or "").strip()
        if not question:
            return JSONResponse({"error": "问题不能为空"}, status_code=400)
        try:
            k = int(payload.get("k", 3))
        except (TypeError, ValueError):
            return JSONResponse({"error": "k 必须是整数"}, status_code=400)
        if k < 1:
            return JSONResponse({"error": "k 必须大于 0"}, status_code=400)
        return answer_question(question, k=k,
                               _state=app.state.rag_state,
                               **app.state.rag_config)

    @app.post("/retrieve")
    def retrieve(payload: dict):
        question = str(payload.get("question") or "").strip()
        if not question:
            return JSONResponse({"error": "问题不能为空"}, status_code=400)
        try:
            k = int(payload.get("k", 3))
        except (TypeError, ValueError):
            return JSONResponse({"error": "k 必须是整数"}, status_code=400)
        if k < 1:
            return JSONResponse({"error": "k 必须大于 0"}, status_code=400)
        cfg = {key: app.state.rag_config[key]
               for key in ("data", "model", "index", "chapter") if key in app.state.rag_config}
        return retrieve_only(question, k=k, _state=app.state.rag_state, **cfg)

    @app.on_event("startup")
    def warm():
        # Load corpus + embedding model once, not per request.
        app.state.rag_state = _load_state(
            app.state.rag_config.get("data", "data"),
            app.state.rag_config.get("model", "BAAI/bge-small-zh-v1.5"),
            app.state.rag_config.get("index", ".rag_index/chunks.npz"),
            app.state.rag_config.get("chapter"))

    return app


def main() -> None:
    try:
        import uvicorn  # noqa: F401
    except ImportError:
        raise SystemExit("缺少服务依赖：.venv/bin/pip install -r requirements-serve.txt")
    parser = argparse.ArgumentParser(description="schopenhauer-rag 问答服务")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--ollama-model", default="qwen2.5:14b")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--chapter")
    args = parser.parse_args()
    app = create_app(data=args.data, model=args.model,
                     ollama_model=args.ollama_model, ollama_host=args.ollama_host,
                     chapter=args.chapter)
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
