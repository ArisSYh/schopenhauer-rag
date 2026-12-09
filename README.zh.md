# 叔本华《人生的智慧》前三章 RAG

面向本地中文文本的检索增强问答系统：只依据书本回答，每个论断带可机器核验的引用，语料没有覆盖的问题明确拒答而不是编造，下面每个数字都来自可复现的评估体系。

**English version: [README.md](README.md)**

## 语料来源与版权

`data/` 中的文本为叔本华《人生的智慧》（韦启昌 译，上海人民出版社）前三章的节选，由项目作者录入，**仅用于个人学习与技术评估**。译文著作权归译者与出版方所有，本仓库不主张任何权利；如有侵权请联系删除（见仓库所有者 GitHub 主页邮箱）。仓库代码部分以 [MIT](LICENSE) 协议开源，语料文本不适用 MIT。详见 [data/README.md](data/README.md)。

## 演示

![演示：提问后返回带引用的回答，引用经运行时校验；语料没覆盖的问题由门控拒答](docs/demo.gif)

正常问答，引用经过运行时校验：

```text
$ python rag_demo.py "叔本华用钟摆比喻说明什么？" --generate

=== 回答 ===
叔本华用钟摆比喻说明人生在痛苦和无聊之间来回摆动。[02_什么是人格.txt#02_什么是人格:028]

[引用校验] 通过：1 个引用均指向检索证据。
```

语料没覆盖的问题，门控直接拒答：

```text
$ python rag_demo.py "庄子对快乐的看法是什么？"

证据不足：当前前三章没有足够依据回答，或请换一种方式提问。
```

三段式完整演示脚本（含旁白）见 [docs/demo-script.md](docs/demo-script.md)；录屏素材照脚本操作即可。

## 环境

Python 3.9+，依赖见 `requirements.txt`（直接依赖，含版本固定）与 `requirements.lock.txt`（完整传递依赖快照，31 个包）：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

生成模型不由本仓库提供，通过本机 Ollama 调用。`.venv/`、`.rag_index/` 均为可重建产物，已列入 `.gitignore`。

可选的 Web 服务（FastAPI + 证据高亮单页）：

```bash
.venv/bin/pip install -r requirements-serve.txt
.venv/bin/python -m schopenhauer_rag.service --port 8000   # 打开 http://localhost:8000
```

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
文本文件 → 标题提取（章/小节 → metadata）→ 段落切块 → 上下文前缀嵌入
        → 语义向量召回 + 罕见词词表锚定（混合检索）→ 注释压制重排
        → 章节多样化 → top-k → 邻块扩展 → 证据门控 → 提示词 / Ollama
```

关键设计（每一条都对应一次有实测记录的失败，见「评估与真实结果」）：

- **上下文前缀嵌入（contextual chunk representation）**：`index_text = 章节标题 / 小节标题 + 正文` 参与向量化和词项统计，`chunk.text` 保持干净用于引用展示。标题中的关键词（如“钟摆”）因此保持可检索。
- **混合检索**：语义余弦分 + 罕见词词表锚定加分（基于语料词表的最大匹配分词，df ≤ 18% 视为罕见，权重 0.25、分母封顶 3），恢复实体类问题（塞万提斯、买多鲁斯）的排序；引号内的原文短语另有 +0.15 锚定。
- **邻块扩展**：top 命中的后两个同文件相邻块作为上下文补入，修复列表型证据（三类需要）被 top-k 截断。
- **证据门控**：top-k 逐块判定（任一块通过即可），检查词项覆盖、注释压制、缺失实体（df=0 词未命中且低分拒答）、章节存在性（问第四章即拒答）与人名覆盖（jieba.posseg 抽取问题中的人名，点名的人不在任何命中块即拒答；组件缺失时静默降级）。
- **生成**：提示词按"回答结构 / 引用规则 / 缺口规则"分组，禁止区间引用与拼接引用；Ollama 固定 `temperature=0` 保证评估可复现。缺口声明是**条件式**的：只有问题确实未被证据覆盖（或多子问题只覆盖一部分）才声明，证据已覆盖时不得用"缺口"收尾——此前无条件要求声明缺口，导致证据充分的回答也以虚假缺口结尾。
- **缺口评估分两级**（`tests/gap_detector.py`）：硬级在完整可答题上判失败；软级只记录不判错，且引号内的内容一律排除，避免把引用原文当成模型自己的判断。
- **引用运行时校验**：回答中的每个 `[...]` 引用必须解析到本次检索提供的证据块，否则带明确纠正指令重试一次；仍失败则在输出中标记"未经核实"而不是静默展示。校验器接受模型实际会输出的三种引用变体，拒绝拼接引用、区间引用和越界编号。CLI、API 与评估脚本走同一条校验路径。

每个 chunk 携带来源文件、稳定块编号、章节编号、章节标题、小节标题、段落编号、段落内字符区间、源文档 SHA-256 与权限组 metadata。

## 全语料基线对比（检索到底值不值）

语料只有 22.7k 字符（约 15k token），能塞进 `qwen2.5:14b` 的 32k 窗口。所以“上检索”这件事本身需要被证明。`tests/run_full_context_ab.py` 让两臂跑同一批题、同一份指令文本，只在上下文策略上不同。

10 题生成集（`tests/FULL_CONTEXT_AB.md`）：检索 **9/10**，全语料 **10/10**；平均 prompt token 786 vs 19,758。唯一失分是 `gen_partial_marriage`：检索只用了 `03:018`，全语料臂多捡到相邻的 `019`（“子女也是产业”）并正确声明了缺口——一次可定位的召回遗漏。

24 题留出集（`tests/FULL_CONTEXT_AB_TEST.md`）：自动判定两臂同为 17/24（人工复核后约 21 vs 19），token 896 vs 19,762，耗时 170s vs 292s。全语料臂的拒答阈值随提示词布局漂移（19→17），**不是稳定的对照物**。

结论：**在这个语料上，检索与全语料没有可复现的正确率差异，而 token 差 22 倍、延迟差 14 倍且可复现——要不要检索由成本决定，不由准确率决定。** 全语料基线的真正价值是排查“某题检索到底漏了什么”，不是当标准答案生成器。

## 评估与真实结果

```bash
.venv/bin/python tests/run_eval.py --split dev             # dev 集：检索+门控分层评估（52题，调参用）
.venv/bin/python tests/run_eval.py --split test            # 留出集：24题，仅最终验收时跑
.venv/bin/python tests/run_generation_eval.py              # 生成评估（10题，需本地 Ollama）
.venv/bin/python tests/test_citations.py                   # 引用校验器单测（无需模型）
.venv/bin/python tests/test_gap_detector.py                # 缺口检测器单测（无需模型）
.venv/bin/python tests/test_index_store.py                 # 索引缓存单测
```

| 项目 | 结果 | 说明 |
|---|---|---|
| 检索/门控，dev（52 题） | **52/52** | 首轮 41/52，六轮改进逐项归因后达成 |
| 检索/门控，留出集（24 题） | **16/24** | 失败全部披露并归因，见下 |
| 生成（10 题） | **9/10** | 唯一失分是可定位的邻块召回遗漏 |

留出集失败的构成（即项目的公开已知问题清单）：改写召回 ×2、跨章召回 ×1、部分涉及召回 ×1、部分涉及误拒 ×1、语义相似域外放行 ×3。修复方向在 dev 集上进行，不对着留出集调参。

方法论保障（分数的可信度取决于过程，而不是数字本身）：

- **dev/test 冻结**：52 题 dev 用于调参；24 题留出集另行新建、对照块清单标注、不参与调参。标注的任何修改记入 `tests/LABEL_CHANGELOG.md`（含「标注不得向实现妥协」的教训）。
- **可复现**：生成温度固定 0、向量索引按指纹缓存、依赖锁定、核心校验器都有免模型单测。

六轮改进的完整叙事（每轮修了什么、五处标注勘误）见 `tests/TEST_RESULTS.md`——**排错过程本身就是简历素材**。

## 测试集

`tests/rag_cases.json`（v5，dev，52 题）与 `tests/rag_test_cases.json`（v1，留出，24 题）：每题标注 chunk 级期望依据（`expected_chunks`）、期望行为（answer/partial/refuse）与失败归因口径；`tests/chunk_listing.txt` 为全部 164 块的编号清单，用于标注对照。错误分类：检索错（门控/召回/范围）、生成错（引用/论点/缺口/拒答）、数据错（标注失效）、结构错误。

## 模块与本地索引

核心实现拆分在 `schopenhauer_rag/`：`corpus.py` 负责读取/清洗/标题提取/切块，`retrieval.py` 负责混合召回与门控（人名检查依赖可选组件 jieba，缺失时自动降级），`index_store.py` 管理版本化向量缓存（指纹含 `index_text`，原子写入+文件锁），`generation.py` 构造提示词、调用 Ollama 并做引用运行时校验，`cli.py` / `rag_demo.py` 提供命令行入口，`service.py` 提供可选的 FastAPI 服务（含证据高亮单页）。默认索引保存在 `.rag_index/chunks.npz`，语料或配置变化自动重建。

## Roadmap

以 GitHub issues 跟踪，当前主题：cross-encoder reranker 替代手调权重、邻块扩展改 ±1 窗口、补第四章语料、query 日志用真实问题扩充评估集、部署打包。

## 项目设计

见 [REQUIREMENTS_AND_ARCHITECTURE.md](REQUIREMENTS_AND_ARCHITECTURE.md)（原始需求与模块边界）。本 README 反映 2026-12 重写后的现状。
