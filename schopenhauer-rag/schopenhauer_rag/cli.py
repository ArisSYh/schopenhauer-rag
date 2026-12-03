from __future__ import annotations

def main() -> None:
    import argparse
    from pathlib import Path
    from .corpus import load_chunks
    from .retrieval import retrieve_embedding, enough_evidence
    from .generation import build_prompt, ask_with_citation_check
    from .index_store import load_or_build
    from sentence_transformers import SentenceTransformer
    parser=argparse.ArgumentParser(description="《人生的智慧》前三章 RAG")
    parser.add_argument("question",nargs="?",help="要检索的问题")
    parser.add_argument("--data",default="data")
    parser.add_argument("--chapter",help="章节过滤，如 01、02、03 或源文件名")
    parser.add_argument("--group",action="append",dest="groups",help="允许访问的权限组，可重复指定；未设置时仅加载 public")
    parser.add_argument("-k",type=int,default=3)
    parser.add_argument("--mode",choices=("embedding",),default="embedding",help="语义向量检索")
    parser.add_argument("--model",default="BAAI/bge-small-zh-v1.5")
    parser.add_argument("--index",default=".rag_index/chunks.npz",help="本地 embedding 缓存文件")
    parser.add_argument("--generate",action="store_true")
    parser.add_argument("--ollama-model",default="qwen2.5:14b")
    parser.add_argument("--ollama-host",default="http://localhost:11434")
    args=parser.parse_args()
    if args.k < 1: parser.error("-k 必须大于 0")
    chunks=load_chunks(Path(args.data), chapter_filter=args.chapter, allowed_groups=set(args.groups or ["public"])); print(f"已加载 {len(chunks)} 个文本块，来源 {len({c.source for c in chunks})} 个。")
    question=(args.question or input("问题：")).strip()
    if not question: raise SystemExit("问题不能为空")
    model=SentenceTransformer(args.model,local_files_only=True)
    vectors,index_status=load_or_build(Path(args.index),chunks,model,args.model)
    print(f"向量索引：{index_status}（{args.index}）")
    hits=retrieve_embedding(question,chunks,args.k,args.model,model=model,chunk_vectors=vectors,chapter_filter=args.chapter)
    print("\n=== 检索依据 ===")
    for i,h in enumerate(hits,1): print(f"\n[{i}] {h.chunk.source}#{h.chunk.chunk_id}｜章节 {h.chunk.chapter}｜段落 {h.chunk.paragraph_id}｜字符 {h.chunk.start_char}:{h.chunk.end_char}｜得分 {h.score:.3f}｜覆盖 {h.coverage:.0%}\n{h.chunk.text}")
    if not enough_evidence(hits,"embedding",question=question,chunks=chunks): print("\n证据不足：当前前三章没有足够依据回答，或请换一种方式提问。"); return
    prompt=build_prompt(question,hits)
    if args.generate:
        answer,check,_first=ask_with_citation_check(prompt,args.ollama_model,args.ollama_host,hits)
        print("\n=== 回答 ===\n"+answer)
        # Citations are verified against the evidence list before being shown.
        # An unverifiable answer is still printed, but marked, so the reader
        # never mistakes a fabricated reference for a checked one.
        if check.valid: print(f"\n[引用校验] 通过：{len(check.cited)} 个引用均指向检索证据。")
        else:
            reason=("引用了证据中不存在的编号："+"、".join(check.unknown)) if check.unknown else "回答未包含任何证据引用"
            print(f"\n[引用校验] 未通过：{reason}。以上回答未经核实，请对照检索依据阅读。")
    else: print("\n=== 回答提示词 ===\n"+prompt)
if __name__=="__main__": main()
