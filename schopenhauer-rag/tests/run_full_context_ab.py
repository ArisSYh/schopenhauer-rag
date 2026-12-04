"""Full-context vs retrieval A/B: accuracy and token cost, same questions,
same instructions, only the context strategy differs.

Why this exists: the corpus is ~22.7k characters (~15k tokens) and fits in
qwen2.5:14b's 32k window. At that size retrieval must justify itself either
by saving tokens or by improving accuracy. This script measures both instead
of assuming either.

Both arms are graded by the same rules:
  引用    every citation resolves to a chunk that arm actually provided
  论点    required claim terms present, forbidden terms absent
  缺口    部分涉及 requires a gap statement; fully covered forbids one (hard tier)
  拒答    out-of-scope question must be refused

Run: .venv/bin/python tests/run_full_context_ab.py
Output: tests/FULL_CONTEXT_AB.md
"""
import json, re, sys, time, urllib.error, urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from schopenhauer_rag.corpus import load_chunks
from schopenhauer_rag.retrieval import retrieve_embedding, enough_evidence
from schopenhauer_rag.generation import (build_prompt, build_full_context_prompt,
                                         ask_ollama, check_citations,
                                         ask_with_citation_check)
from schopenhauer_rag.index_store import load_or_build
from gap_detector import gap_statements

DEFAULT_SPEC = Path(__file__).with_name("generation_cases.json")
MODEL_OVERRIDE = ""
# Full-context prompts are ~15k tokens; without this the server truncates and
# the comparison would measure truncation instead of strategy.
NUM_CTX = 32768
GAP_MARKERS = ["未提及", "没有提及", "未涉及", "缺口", "有限", "并未", "无法从", "不在书", "没有明确",
               "极少", "零星", "没有给出", "没有展开", "未提供", "没有具体", "没有专门", "没有讨论",
               "没有涉及", "没有直接", "未直接"]
ABSTAIN_MARKERS = ["无法从", "没有找到", "书中没有", "未提及", "不在本书", "无法回答", "没有依据",
                   "无法确定", "未涉及", "书中并未", "没有相关"]


def looks_abstained(answer: str) -> bool:
    """Heuristic for the no-gate arm: there is no gate to consult, so
    abstention has to be read off the answer. Short answers carrying an
    explicit 'cannot find it in the book' phrase count as abstention; long
    answers are treated as substantive even if they mention a gap."""
    return len(answer) <= 150 and any(m in answer for m in ABSTAIN_MARKERS)


def normalize(case):
    """generation_cases.json and rag_test_cases.json use different field names.
    Mapped here so one grader serves both; gap grading only applies where the
    case actually carries a gap label, otherwise a legitimate gap statement
    would be scored as a false gap."""
    c = dict(case)
    c["expect_abstain"] = case.get("expect_abstain", case.get("expected_answerable") is False)
    c["required_claim_terms"] = case.get("required_claim_terms", case.get("must_contain", []))
    c["grade_gap"] = "expect_gap" in case
    return c


def grade(case, answer, citation_ok, all_cited_valid):
    """Identical grading for both arms. Returns (passed, reasons)."""
    reasons = []
    if case.get("expect_abstain"):
        return (True, []) if looks_abstained(answer) else (False, ["未拒答"])
    if not citation_ok: reasons.append("引用无效")
    if not all(t in answer for t in case.get("required_claim_terms", [])): reasons.append("缺论点词")
    for group in case.get("required_claim_groups", []):
        if not any(t in answer for t in group): reasons.append("缺论点词")
    if any(t in answer for t in case.get("forbidden_claim_terms", [])): reasons.append("含禁用内容")
    if case.get("grade_gap") and case.get("expect_gap") and not any(m in answer for m in GAP_MARKERS):
        reasons.append("未声明缺口")
    if case.get("grade_gap") and not case.get("expect_gap"):
        hard, _ = gap_statements(answer)
        if hard: reasons.append("虚假缺口")
    return (not reasons, reasons)


def run(spec_path: Path, report_path: Path):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    # The Ollama model is a property of the run, not of the question file:
    # rag_test_cases.json stores the *embedding* model in "model".
    model_name = spec.get("ollama_model") or json.loads(DEFAULT_SPEC.read_text(encoding="utf-8"))["model"]
    if MODEL_OVERRIDE: model_name = MODEL_OVERRIDE
    host = "http://localhost:11434"
    try:
        with urllib.request.urlopen(urllib.request.Request(host + "/api/tags"), timeout=3) as r:
            if model_name not in {m.get("name") for m in json.loads(r.read()).get("models", [])}:
                raise RuntimeError(f"model not installed: {model_name}")
    except Exception as e:
        report_path.write_text(f"# 全语料 vs 检索 A/B\n\n状态：BLOCKED（{e}）\n", encoding="utf-8")
        print("BLOCKED:", e); return 2

    chunks = load_chunks(ROOT / "data")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5", local_files_only=True)
    vec, _ = load_or_build(ROOT / ".rag_index/chunks.npz", chunks, model, "BAAI/bge-small-zh-v1.5")

    # A full-context arm costs ~2 min per question, so a single timeout must
    # not throw away an hour of work: each finished case is appended to a
    # sidecar file and skipped on the next run.
    partial = report_path.with_suffix(".partial.jsonl")
    rows = []
    if partial.exists():
        rows = [json.loads(l) for l in partial.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"resume: {len(rows)} cases already done")
    done = {r["id"] for r in rows}
    pending = [normalize(c) for c in spec["cases"] if c["id"] not in done]
    if not pending:
        print("nothing to do")
    recs = {}

    # The two arms run in separate passes on purpose. Ollama keeps one KV
    # cache slot, so interleaving a ~900-token retrieval prompt between two
    # ~19,750-token prompts evicts the shared evidence prefix and forces a
    # full prefill every single question. Grouping the full-context calls
    # back to back makes the corpus a stable prefix: first call pays ~150s
    # of prefill, the rest drop to seconds. Both arms are stateless, so the
    # order cannot affect any answer.
    if pending:
        print(f"pass 1/2: retrieval arm, {len(pending)} questions")
    for case in pending:
        q = case["question"]
        rec = {"id": case["id"], "category": case.get("category", "-"), "question": q}
        hits = retrieve_embedding(q, chunks, 3, "BAAI/bge-small-zh-v1.5", model=model, chunk_vectors=vec)
        gated = enough_evidence(hits, "embedding", question=q, chunks=chunks)
        st_a = {}
        if not gated:
            a_ans, a_cite = "", None
            a_pass, a_why = (True, []) if case.get("expect_abstain") else (False, ["门控拒答"])
        else:
            # Production path, including its one citation-retry: measuring a
            # bare single call would understate the shipped system.
            a_ans, a_cite, _first = ask_with_citation_check(
                build_prompt(q, hits), model_name, host, hits, stats=st_a)
            a_pass, a_why = grade(case, a_ans, a_cite.valid, True)
        rec.update(rag_answer=a_ans, rag_pass=a_pass, rag_why=a_why,
                   rag_prompt_tokens=st_a.get("prompt_tokens", 0),
                   rag_answer_tokens=st_a.get("answer_tokens", 0),
                   rag_seconds=round((st_a.get("prompt_ns", 0) + st_a.get("answer_ns", 0)) / 1e9, 1),
                   rag_gated=gated, rag_hits=len(hits))
        recs[case["id"]] = rec
        print(f"  {case['id']:28} rag={'PASS' if a_pass else 'FAIL'} {rec['rag_prompt_tokens']:>6}tok")

    if pending:
        print(f"pass 2/2: full-context arm, {len(pending)} questions")
    shim = [type("H", (), {"chunk": c})() for c in chunks]
    for case in pending:
        rec = recs[case["id"]]
        st_b = {}
        full_prompt = build_full_context_prompt(case["question"], chunks)
        try:
            b_ans = ask_ollama(full_prompt, model_name, host, num_ctx=NUM_CTX, stats=st_b)
        except Exception as e:
            # A 20k-token prefill occasionally outruns the socket timeout; that
            # is a per-question failure, not a reason to abandon the run.
            rec.update(full_answer=f"（调用失败：{e}）", full_pass=False, full_why=[f"异常:{type(e).__name__}"],
                       full_prompt_tokens=0, full_answer_tokens=0, full_seconds=0, full_cited=0, full_unknown=0)
            rows.append(rec)
            with partial.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  {case['id']:28} full=ERROR"); continue
        b_cite = check_citations(b_ans, shim)
        # Same one-retry policy as arm A, otherwise the comparison would
        # charge one arm for a weakness the other is allowed to correct.
        if not b_cite.valid:
            b_ans = ask_ollama(
                f"{full_prompt}\n\n你上一次的回答引用了证据列表中不存在的编号，或者没有给出任何引用。"
                "请重新回答，引用时逐字复制证据条目方括号内的完整编号。",
                model_name, host, num_ctx=NUM_CTX, stats=st_b)
            b_cite = check_citations(b_ans, shim)
        b_pass, b_why = grade(case, b_ans, b_cite.valid, True)
        rec.update(full_answer=b_ans, full_pass=b_pass, full_why=b_why,
                   full_prompt_tokens=st_b.get("prompt_tokens", 0),
                   full_answer_tokens=st_b.get("answer_tokens", 0),
                   full_seconds=round((st_b.get("prompt_ns", 0) + st_b.get("answer_ns", 0)) / 1e9, 1),
                   full_cited=len(b_cite.cited), full_unknown=len(b_cite.unknown))
        rows.append(rec)
        with partial.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {case['id']:28} full={'PASS' if b_pass else 'FAIL'} {rec['full_prompt_tokens']:>6}tok "
              f"{rec['full_seconds']:.0f}s")

    # ---- report ----
    n = len(rows)
    rag_ok = sum(r["rag_pass"] for r in rows); full_ok = sum(r["full_pass"] for r in rows)
    rt = sum(r["rag_prompt_tokens"] for r in rows); ft = sum(r["full_prompt_tokens"] for r in rows)
    ra = sum(r["rag_answer_tokens"] for r in rows); fa = sum(r["full_answer_tokens"] for r in rows)
    rs = sum(r["rag_seconds"] for r in rows); fs = sum(r["full_seconds"] for r in rows)

    L = ["# 全语料 vs 检索：正确率与 token 对比", "",
         f"执行时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}  ",
         f"模型：`{model_name}`（temperature=0，num_ctx={NUM_CTX}）  ",
         f"用例：`{spec_path.name}`（{n} 题）  ",
         f"语料：{len(chunks)} 块 / {sum(len(c.text) for c in chunks)} 字符", "",
         "## 汇总结论", "",
         "| 指标 | 检索（A） | 全语料（B） | 差异 |", "|---|---|---|---|",
         f"| 正确率 | {rag_ok}/{n} | {full_ok}/{n} | {rag_ok - full_ok:+d} 题 |",
         f"| 平均 prompt token | {rt/n:.0f} | {ft/n:.0f} | {(rt-ft)/ft*100:+.1f}%（A 相对 B） |",
         f"| prompt token 合计 | {rt} | {ft} | 节省 {ft-rt}（{100*(ft-rt)/ft:.1f}%） |",
         f"| 平均输出 token | {ra/n:.0f} | {fa/n:.0f} | — |",
         f"| 累计耗时（秒） | {rs:.0f} | {fs:.0f} | — |", "",
         "## 逐题结果", "",
         "| ID | 类别 | 检索 | 检索 token | 全语料 | 全语料 token | 失败原因 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        why = ""
        if not r["rag_pass"]: why += "A:" + "/".join(r["rag_why"]) + " "
        if not r["full_pass"]: why += "B:" + "/".join(r["full_why"])
        L.append(f"| {r['id']} | {r['category']} | {'PASS' if r['rag_pass'] else 'FAIL'} | "
                 f"{r['rag_prompt_tokens']} | {'PASS' if r['full_pass'] else 'FAIL'} | "
                 f"{r['full_prompt_tokens']} | {why.strip()} |")
    L += ["", "## 答案全文", ""]
    for r in rows:
        L += [f"### {r['id']}（{r['category']}）", "", f"**问题**：{r['question']}", "",
              f"**检索（{r['rag_prompt_tokens']} tok，{r['rag_hits']} 块，门控{'通过' if r['rag_gated'] else '拒答'}）**："
              + ("（未生成）" if not r["rag_answer"] else ""), ""]
        if r["rag_answer"]: L += [r["rag_answer"], ""]
        L += [f"**全语料（{r['full_prompt_tokens']} tok，引用 {r['full_cited']} 条，无法解析 {r['full_unknown']} 条）**：", "",
              r["full_answer"], ""]
    L += ["", "## 口径说明", "",
          "- 两臂使用**同一份指令文本**（`generation._rules`），差异有三处，均为已知且有理由的：证据块、全语料专属的覆盖说明、**布局**（A 臂问题在前，B 臂问题在最后）。",
          "- 布局差异是为了让 164 块语料成为稳定前缀，从而复用 Ollama 的 KV 缓存：不这么做，每道题都要重新 prefill 约 19.7k token（实测 117–160 秒/题）；问题后置后从第二题起 prefill 降到 0.3–0.5 秒。两臂因此**分两轮跑**，否则检索臂的短 prompt 会把共享前缀挤出缓存槽。",
          "- 布局不是纯性能开关：同一份语料、同一批题，问题前置时 B 得 19/24，问题后置时 17/24，差异集中在“部分涉及”与“应拒答”两类（见人工复核）。这说明两臂的正确率差异在布局级别的扰动范围内，不能当作策略优劣的证据。",
          "- token 数为 Ollama 返回的 `prompt_eval_count` / `eval_count`，非字符估算。",
          "- 全语料臂无门控，拒答题是否拒答由答案文本启发式判定（≤150 字且含明确无法找到的表述），需人工复核；回答里没有引用也会因 `check_citations` 判为未通过。",
          "- 引用校验两臂同一函数：A 臂只能引用检索到的块，B 臂可引用任一语料块。", ""]
    report_path.write_text("\n".join(L), encoding="utf-8")
    partial.unlink(missing_ok=True)
    print(f"\nA {rag_ok}/{n}, B {full_ok}/{n}; tokens A={rt} B={ft}")
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="全语料 vs 检索 A/B")
    ap.add_argument("--cases", default=str(DEFAULT_SPEC))
    ap.add_argument("--report", default=str(Path(__file__).with_name("FULL_CONTEXT_AB.md")))
    ap.add_argument("--ollama-model", default="")
    a = ap.parse_args()
    MODEL_OVERRIDE = a.ollama_model
    raise SystemExit(run(Path(a.cases), Path(a.report)))
