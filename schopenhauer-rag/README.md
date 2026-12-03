# 叔本华《人生的智慧》前三章 RAG

面向本地中文文本的检索增强问答系统，语料位于 `data/`，覆盖第一章“生命的划分”、第二章“什么是人格”和第三章“人能拥有什么”。当前数据为节选文本，回答范围以实际收录文本为准；明确域外或语料缺失的问题会被拒答。

## 环境

Python 3.9+，依赖见 `requirements.txt`（直接依赖，含版本固定）与 `requirements.lock.txt`（完整传递依赖快照，31 个包）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

生成模型不由本仓库提供，通过本机 Ollama 调用。`.venv/`、`.rag_index/` 均为可重建产物，已列入 `.gitignore`。

## 快速开始

```bash
.venv/bin/python rag_demo.py "为什么叔本华认为人格影响幸福？"
```

默认使用语义向量检索，先展示可追溯的证据和回答提示词。使用本地 Ollama 生成回答：

```bash
.venv/bin/python rag_demo.py --generate --ollama-model qwen2.5:14b "财富为什么不能单独决定幸福？"
```

常用选项：`--data data`、`-k 3`、`--model BAAI/bge-small-zh-v1.5`、`--ollama-host http://localhost:11434`、`--chapter 01|02|03`。语义模型不可用时会报错，不会静默切回词项检索。

## 架构与管线

```text
文本文件 → 标题提取（章/小节 → metadata）→ 句边界切块 → 上下文前缀嵌入
        → 语义向量召回 + 罕见词词表锚定（混合检索）→ 注释压制重排
        → 章节多样化 → top-k → 邻块扩展 → 证据门控 → 提示词 / Ollama
```

关键设计：

- **句边界切块**：段落按句子贪心装箱，重叠按整句回退，不截断句子；章节标题与小节标题提取为 metadata，不作为正文块索引。
- **上下文前缀嵌入（contextual chunk representation）**：`index_text = 章节标题 / 小节标题 + 正文` 参与向量化和词项统计，`chunk.text` 保持干净用于引用展示。标题中的关键词（如“钟摆”）因此保持可检索。
- **混合检索**：语义余弦分 + 罕见词词表锚定加分（基于语料词表的最大匹配分词，df ≤ 18% 视为罕见，权重 0.25、分母封顶 3），恢复实体类问题（塞万提斯、买多鲁斯）的排序；引号内的原文短语另有 +0.15 锚定。
- **邻块扩展**：top 命中的后两个同文件相邻块作为上下文补入，修复列表型证据（三类需要）被 top-k 截断。
- **证据门控**：top-k 逐块判定（任一块通过即可），检查词项覆盖、注释压制、缺失实体（df=0 词未命中且低分拒答）、章节存在性（问第四章即拒答）与人名覆盖（jieba.posseg 抽取问题中的人名，点名的人不在任何命中块即拒答；组件缺失时静默降级）。
- **生成**：提示词附带章节/小节位置与示例引用编号，禁止区间引用与拼接引用；Ollama 固定 `temperature=0` 保证评估可复现。
- **引用运行时校验**：回答中的每个 `[...]` 引用必须解析到本次检索提供的证据块，否则带明确纠正指令重试一次；仍失败则在输出中标记"未经核实"而不是静默展示。校验器接受模型实际会输出的三种引用变体（完整式 / 文件名+编号 / 词干+编号），拒绝拼接引用（文件名与编号分属不同块）、区间引用（`016-019`）和超出证据列表的编号。CLI 与评估脚本走同一条校验路径。

每个 chunk 携带来源文件、稳定块编号、章节编号、章节标题、小节标题、段落编号、段落内字符区间、源文档 SHA-256 与权限组 metadata。

## 评估与真实结果

```bash
.venv/bin/python tests/run_eval.py --split dev             # dev 集：检索+门控分层评估（52题，调参用）
.venv/bin/python tests/run_eval.py --split test            # 留出集：24题，仅最终验收时跑
.venv/bin/python tests/run_generation_eval.py              # 生成评估（10题，需本地 Ollama）
.venv/bin/python tests/test_citations.py                   # 引用校验器单测（无需模型）
.venv/bin/python tests/test_index_store.py                 # 索引缓存单测
```

当前战绩（2026-12-02，详见 `tests/TEST_RESULTS.md` 与 `tests/GENERATION_RESULTS.md`）：

- **检索/门控：52/52**，分层覆盖事实型（21）、改写（3）、跨章综合（6）、部分涉及（6）、应拒答（10）、边界结构（6）。
- **生成：10/10**（temperature=0），覆盖事实、跨章、部分涉及（要求缺口声明）与拒答四类行为；检查引用是否属于实际证据、必要论点词（支持同义词组）、缺口声明关键词。

改进轮次：首轮分层评估 **41/52**（召回错 5、门控错 6），逐项归因后实施六轮改进（上下文前缀、混合检索、邻块扩展、引号锚定、门控改造、人名实体覆盖检查）复测至 **52/52**；期间同时发现 5 处评估标注自身的错误并修正。生成评估从 **4/10** 经提示词/评估器修复（区间引用、证据标题注入、引用变体归一化、temperature 固定）提升至 **10/10**。

方法论教训：长 chunk_id（文件名重复两次）会显著降低 LLM 引用复刻准确率；阈值类门控对「语义缺特征」型越界问题（庄子/尼采不在语料但主题词高频）基本无效，第 6 轮的人名覆盖检查改为按「问题点名的实体是否被证据覆盖」判定，与嵌入分数高低解耦。

## 测试集

`tests/rag_cases.json`（v5）：52 题，每题标注 chunk 级期望依据（`expected_chunks`）、期望行为（answer/partial/refuse）与失败归因口径；`tests/chunk_listing.txt` 为全部 164 块的编号清单，用于标注对照。错误分类：检索错（门控/召回/范围）、生成错（引用/论点/缺口/拒答）、数据错（标注失效）、结构错误。

## 模块与本地索引

核心实现拆分在 `schopenhauer_rag/`：`corpus.py` 负责读取/清洗/标题提取/切块，`retrieval.py` 负责混合召回与门控（人名检查依赖可选组件 jieba，缺失时自动降级），`index_store.py` 管理版本化向量缓存（指纹含 `index_text`，原子写入+文件锁），`generation.py` 构造提示词并调用 Ollama，`cli.py` 提供命令行入口。默认索引保存在 `.rag_index/chunks.npz`，语料或配置变化自动重建。

## 项目设计

见 [REQUIREMENTS_AND_ARCHITECTURE.md](REQUIREMENTS_AND_ARCHITECTURE.md)（原始需求与模块边界）。本 README 的架构与结果反映 2026-12-02 重写后的现状。
