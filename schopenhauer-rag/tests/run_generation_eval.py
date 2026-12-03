#!/usr/bin/env python3
"""Optional Ollama grounded-answer evaluation; reports BLOCKED if Ollama is offline.

Generation failure taxonomy written to GENERATION_RESULTS.md:
  生成错-引用   answer cites no source or cites a chunk outside the retrieved evidence
  生成错-论点   required claim terms missing / forbidden terms present
  生成错-缺口   partial-coverage question answered without declaring the gap
  生成错-拒答   out-of-scope question was not abstained (or was wrongly abstained)
"""
import json, re, sys, urllib.error, urllib.request
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from schopenhauer_rag.corpus import load_chunks
from schopenhauer_rag.retrieval import retrieve_embedding,enough_evidence
from schopenhauer_rag.generation import build_prompt,ask_ollama
from schopenhauer_rag.index_store import load_or_build
SPEC=Path(__file__).with_name('generation_cases.json'); REPORT=Path(__file__).with_name('GENERATION_RESULTS.md')
GAP_MARKERS=["未提及","没有提及","未涉及","缺口","有限","并未","无法从","不在书","没有明确","极少","零星","没有给出","没有展开","未提供","没有具体","没有专门","没有讨论","没有涉及","没有直接","未直接"]

def run():
 spec=json.loads(SPEC.read_text(encoding='utf-8')); host='http://localhost:11434'
 try:
  req=urllib.request.Request(host+'/api/tags')
  with urllib.request.urlopen(req,timeout=2) as r: tags=json.loads(r.read())
  names={x.get('name') for x in tags.get('models',[])}
  if spec['model'] not in names: raise RuntimeError('Ollama model is not installed: '+spec['model'])
 except Exception as e:
  REPORT.write_text(f"# 生成答案评测\n\n状态：BLOCKED（无法访问 Ollama 或模型未安装）\n\n原因：`{e}`\n\n执行时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}\n",encoding='utf-8'); print('BLOCKED:',e); return 2
 chunks=load_chunks(ROOT/'data'); from sentence_transformers import SentenceTransformer
 model=SentenceTransformer('BAAI/bge-small-zh-v1.5',local_files_only=True); vec,status=load_or_build(ROOT/'.rag_index/chunks.npz',chunks,model,'BAAI/bge-small-zh-v1.5')
 rows=[]
 for case in spec['cases']:
  hits=retrieve_embedding(case['question'],chunks,3,'BAAI/bge-small-zh-v1.5',model=model,chunk_vectors=vec)
  gated=enough_evidence(hits,'embedding',question=case['question'],chunks=chunks)
  if not gated:
   answer=''; passed=case.get('expect_abstain',False); err='生成错-拒答' if not passed else '通过'
  elif case.get('expect_abstain'):
   answer=''; passed=False; err='生成错-拒答'
  else:
   answer=ask_ollama(build_prompt(case['question'],hits),spec['model'],host)
   source_refs={f'{h.chunk.source}#{h.chunk.chunk_id}' for h in hits}
   # Citation variants produced by LLMs are normalized before the membership
   # check: [file.txt#stem:006] (canonical), [file#stem:016], [file:016],
   # [file.txt#007]. What matters for traceability is that the reference
   # resolves to an actual evidence chunk, not byte-exact formatting.
   # Fabricated names/stitched refs still fail the membership test.
   def normalize_citation(ref):
    m=re.match(r'^\s*([^\[\]#:]+?)(?:\.txt)?\s*[#:]\s*(?:([^\[\]#:]+?)\s*[:#]\s*)?(\d{2,})\s*$',ref)
    if not m: return ref
    stem=m.group(1)
    return f'{stem}.txt#{stem}:{m.group(3)}'
   raw=set(re.findall(r'\[([^\[\]]+)\]',answer))
   citations={normalize_citation(r) for r in raw if re.search(r'[#:]',r) and re.search(r'\d{2,}',r)}
   passed=True; err='通过'
   def fail(e):
    nonlocal passed,err
    passed=False
    if err=='通过': err=e
   if not (bool(citations) and citations.issubset(source_refs)): fail('生成错-引用')
   if not all(t in answer for t in case.get('required_claim_terms',[])): fail('生成错-论点')
   # Synonym groups: a claim is present if any member of each group appears
   # (痛苦与厌倦/无聊, 人格/个性/性格 — string equality cannot capture
   # semantic equivalence).
   for group in case.get('required_claim_groups',[]):
    if not any(t in answer for t in group): fail('生成错-论点')
   if any(t in answer for t in case.get('forbidden_claim_terms',[])): fail('生成错-论点')
   if case.get('expect_gap') and not any(m in answer for m in GAP_MARKERS): fail('生成错-缺口')
  rows.append((case,passed,err,answer))
 ok=sum(p for _,p,_,_ in rows); lines=['# 生成答案评测','',f"执行时间：{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')}",f"Ollama 模型：`{spec['model']}`",f"向量索引：{status}",f"用例集：[`generation_cases.json`](generation_cases.json)（version {spec['version']}）",'',f'## 结果：{ok}/{len(rows)} 通过','','| ID | 类别 | 结果 | 错误分类 | 答案 / 说明 |','|---|---|---|---|---|']
 for c,p,e,a in rows:
  safe=a.replace('|','\\|').replace(chr(10),' ')
  lines.append(f"| {c['id']} | {c.get('category','-')} | {'PASS' if p else 'FAIL'} | {e} | {safe} |")
 fails=[(c,e,a) for c,p,e,a in rows if not p]
 lines+=['','## 失败分类','']
 if fails:
  for c,e,a in fails: lines.append(f"- {c['id']}（{e}）")
 else: lines.append('本轮无失败。')
 lines += ['', '## 评估口径', '', '自动检查答案是否包含引用、引用是否属于检索命中来源、是否包含必要论点词及禁用内容，以及部分涉及型问题是否声明了证据缺口（关键词近似匹配，需人工复核）。语义正确性仍需人工复核；LLM 自动指标不等于事实正确证明。','']
 REPORT.write_text('\n'.join(lines),encoding='utf-8'); print(f'{ok}/{len(rows)} passed'); return 0 if ok==len(rows) else 1
if __name__=='__main__': raise SystemExit(run())
