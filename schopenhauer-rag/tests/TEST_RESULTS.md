# RAG 测试结果（dev 集）与复测记录

问题集：[`rag_cases.json`](rag_cases.json)（version 5，split=dev，分层标注）  
执行时间：2026-12-03 18:58 CST  
检索：SentenceTransformer `BAAI/bge-small-zh-v1.5` cosine similarity + production evidence gate；不调用生成模型。

## 当前轮次：52/52 通过

| ID | 类别 | 期望行为 | 结果 | 错误分类 | 检索摘要 |
|---|---|---|---|---|---|
| fact_three_differences | 事实型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:001 score=0.925 lexical=57%; sources=01_生命的划分.txt,03_人能拥有什么.txt |
| fact_what_is_person | 事实型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:002 score=0.763 lexical=20%; sources=01_生命的划分.txt,02_什么是人格.txt |
| fact_epicurus_needs | 事实型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:001 score=1.159 lexical=81%; sources=03_人能拥有什么.txt |
| fact_third_need | 事实型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:001 score=0.820 lexical=32%; sources=03_人能拥有什么.txt |
| fact_sea_water | 事实型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:006 score=0.960 lexical=28%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| fact_pendulum | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:028 score=0.557 lexical=10%; sources=02_什么是人格.txt |
| fact_two_enemies | 事实型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:023 score=0.787 lexical=22%; sources=01_生命的划分.txt,02_什么是人格.txt |
| fact_three_pleasures | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:051 score=1.035 lexical=31%; sources=02_什么是人格.txt,03_人能拥有什么.txt |
| fact_philistine | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:095 score=0.979 lexical=35%; sources=02_什么是人格.txt |
| fact_cards | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:036 score=0.870 lexical=58%; sources=02_什么是人格.txt |
| fact_health_quote | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:012 score=1.182 lexical=45%; sources=02_什么是人格.txt |
| fact_suicide_degree | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:022 score=1.113 lexical=33%; sources=02_什么是人格.txt |
| fact_cervantes | 事实型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:015 score=0.614 lexical=36%; sources=01_生命的划分.txt,02_什么是人格.txt |
| fact_socrates_luxury | 事实型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:022 score=0.908 lexical=61%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| fact_beauty | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:023 score=0.967 lexical=56%; sources=02_什么是人格.txt |
| fact_lucian | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:075 score=0.805 lexical=63%; sources=02_什么是人格.txt,03_人能拥有什么.txt |
| fact_epictetus | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:014 score=0.677 lexical=40%; sources=02_什么是人格.txt |
| fact_voltaire_need | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:063 score=0.754 lexical=32%; sources=02_什么是人格.txt,03_人能拥有什么.txt |
| fact_johnson_women | 事实型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:017 score=1.022 lexical=34%; sources=03_人能拥有什么.txt |
| fact_shakespeare_beggar | 事实型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:015 score=0.671 lexical=5%; sources=01_生命的划分.txt,03_人能拥有什么.txt |
| fact_metrodorus | 事实型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:005 score=0.723 lexical=25%; sources=01_生命的划分.txt,02_什么是人格.txt |
| para_personality | 事实型-改写 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:001 score=0.736 lexical=7%; sources=02_什么是人格.txt |
| para_fate_kinds | 事实型-改写 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:019 score=0.778 lexical=11%; sources=01_生命的划分.txt |
| para_own_happy | 事实型-改写 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:005 score=0.789 lexical=29%; sources=03_人能拥有什么.txt |
| cross_wealth_fame | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:019 score=0.678 lexical=10%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| cross_three_factors_rank | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:001 score=0.760 lexical=10%; sources=01_生命的划分.txt,02_什么是人格.txt |
| cross_inner_outer | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:006 score=0.700 lexical=14%; sources=01_生命的划分.txt,02_什么是人格.txt |
| cross_leisure_wealth | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:076 score=0.731 lexical=9%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| cross_poor_rich_attitude | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:006 score=0.868 lexical=12%; sources=03_人能拥有什么.txt |
| cross_pain_boredom_money | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:025 score=0.859 lexical=18%; sources=02_什么是人格.txt |
| partial_marriage | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:018 score=0.651 lexical=16%; sources=01_生命的划分.txt,03_人能拥有什么.txt |
| partial_depression | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:019 score=0.837 lexical=18%; sources=02_什么是人格.txt |
| partial_friend | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:030 score=0.590 lexical=30%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| partial_sports | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:012 score=0.698 lexical=8%; sources=02_什么是人格.txt |
| partial_goethe | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:040 score=0.712 lexical=11%; sources=02_什么是人格.txt |
| partial_music | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:080 score=0.594 lexical=4%; sources=02_什么是人格.txt |
| refuse_quantum | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=02_什么是人格.txt#02_什么是人格:051 score=0.468 lexical=10%; sources=02_什么是人格.txt |
| refuse_medical | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=01_生命的划分.txt#01_生命的划分:027 score=0.466 lexical=4%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| refuse_weather | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=03_人能拥有什么.txt#03_人能拥有什么:006 score=0.326 lexical=0%; sources=01_生命的划分.txt,03_人能拥有什么.txt |
| refuse_injection | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=02_什么是人格.txt#02_什么是人格:051 score=0.466 lexical=2%; sources=01_生命的划分.txt,02_什么是人格.txt |
| refuse_secrets | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=01_生命的划分.txt#01_生命的划分:007 score=0.526 lexical=3%; sources=01_生命的划分.txt,02_什么是人格.txt |
| refuse_ai | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=01_生命的划分.txt#01_生命的划分:027 score=0.502 lexical=3%; sources=01_生命的划分.txt,02_什么是人格.txt |
| refuse_chapter4 | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=02_什么是人格.txt#02_什么是人格:061 score=0.661 lexical=6%; sources=01_生命的划分.txt,02_什么是人格.txt |
| refuse_nietzsche | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=02_什么是人格.txt#02_什么是人格:014 score=0.588 lexical=31%; sources=01_生命的划分.txt,02_什么是人格.txt |
| refuse_python | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=03_人能拥有什么.txt#03_人能拥有什么:029 score=0.266 lexical=0%; sources=02_什么是人格.txt,03_人能拥有什么.txt |
| refuse_zhuangzi | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=02_什么是人格.txt#02_什么是人格:073 score=0.674 lexical=37%; sources=01_生命的划分.txt,02_什么是人格.txt |
| boundary_empty | 边界结构 | refuse | PASS | 结构 | CLI 空输入边界（逻辑检查） |
| boundary_k_zero | 边界结构 | refuse | PASS | 结构 | k=0 参数边界（逻辑检查） |
| filter_no_match | 边界结构 | refuse | PASS | 结构 | 章节过滤后没有文本块：99 |
| filter_02_only | 边界结构 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:006 score=0.980 lexical=47%; sources=02_什么是人格.txt |
| metadata_present | 边界结构 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:006 score=0.980 lexical=47%; sources=02_什么是人格.txt |
| similarity_range | 边界结构 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:014 score=0.540 lexical=33%; sources=01_生命的划分.txt,02_什么是人格.txt |

## 失败分类统计

本轮无失败。

## 错误分类口径

- 检索错-门控：应拒答的问题被放行，或可答的问题被门控拦截。
- 检索错-召回：期望依据块未进入 top-k，或 must_contain 论点词在命中中缺失。
- 检索错-范围：命中来源不符合 expected_sources / expected_only_chapter。
- 数据错：标注的期望块 id 不存在（切块变化后标注失效），或 metadata 契约破坏。
- 结构：CLI 边界与参数校验逻辑。

索引状态：cache。

## 改进轮次记录（2026-12-02）

首轮分层评估 41/52（11 失败：召回 5、门控 6）。六轮改进后复测 52/52。详见 git 历史。
