# RAG 测试结果（test 集）与复测记录

问题集：[`rag_test_cases.json`](rag_test_cases.json)（version 1，split=test，分层标注）  
执行时间：2026-12-03 18:58 CST  
检索：SentenceTransformer `BAAI/bge-small-zh-v1.5` cosine similarity + production evidence gate；不调用生成模型。

## 当前轮次：16/24 通过

| ID | 类别 | 期望行为 | 结果 | 错误分类 | 检索摘要 |
|---|---|---|---|---|---|
| t_fact_plato_two_kinds | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:018 score=0.866 lexical=52%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| t_fact_horace_fool | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:046 score=0.945 lexical=55%; sources=02_什么是人格.txt |
| t_fact_descartes_hermit | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:044 score=1.004 lexical=33%; sources=01_生命的划分.txt,02_什么是人格.txt |
| t_fact_juvenal_scope | 事实型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:029 score=1.196 lexical=44%; sources=03_人能拥有什么.txt |
| t_fact_three_pleasures_highest | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:054 score=0.723 lexical=11%; sources=02_什么是人格.txt |
| t_fact_self_sufficiency | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:042 score=1.044 lexical=33%; sources=01_生命的划分.txt,02_什么是人格.txt |
| t_fact_diogenes_socrates | 事实型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:076 score=0.740 lexical=51%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| t_fact_odyssey_quote | 事实型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:007 score=0.857 lexical=29%; sources=03_人能拥有什么.txt |
| t_fact_para_leisure_stagnation | 事实型-改写 | answer | FAIL | 检索错-召回 | answerable=True; top=02_什么是人格.txt#02_什么是人格:081 score=0.750 lexical=10%; sources=02_什么是人格.txt |
| t_fact_para_lucian_treasure | 事实型-改写 | answer | FAIL | 检索错-召回 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:016 score=0.716 lexical=13%; sources=02_什么是人格.txt,03_人能拥有什么.txt |
| t_cross_inheritance_fortune | 跨章综合型 | answer | FAIL | 检索错-召回 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:013 score=0.934 lexical=5%; sources=03_人能拥有什么.txt |
| t_cross_merchant_capital | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:013 score=0.852 lexical=14%; sources=03_人能拥有什么.txt |
| t_cross_health_mood | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:010 score=0.970 lexical=17%; sources=02_什么是人格.txt |
| t_cross_wealth_culture | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=01_生命的划分.txt#01_生命的划分:029 score=0.914 lexical=16%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| t_cross_idle_danger | 跨章综合型 | answer | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:081 score=0.850 lexical=31%; sources=02_什么是人格.txt |
| t_partial_old_age | 部分涉及型 | partial | FAIL | 检索错-召回 | answerable=True; top=01_生命的划分.txt#01_生命的划分:020 score=0.649 lexical=5%; sources=01_生命的划分.txt,02_什么是人格.txt |
| t_partial_friendship | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=02_什么是人格.txt#02_什么是人格:099 score=0.531 lexical=8%; sources=02_什么是人格.txt,03_人能拥有什么.txt |
| t_partial_war | 部分涉及型 | partial | FAIL | 检索错-门控 | answerable=False; top=02_什么是人格.txt#02_什么是人格:053 score=0.441 lexical=8%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| t_partial_honesty_politics | 部分涉及型 | partial | PASS | 通过 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:024 score=0.812 lexical=39%; sources=01_生命的划分.txt,03_人能拥有什么.txt |
| t_refuse_similar_stoicism | 应拒答型 | refuse | FAIL | 检索错-门控 | answerable=True; top=02_什么是人格.txt#02_什么是人格:083 score=0.759 lexical=6%; sources=02_什么是人格.txt |
| t_refuse_similar_love | 应拒答型 | refuse | FAIL | 检索错-门控 | answerable=True; top=02_什么是人格.txt#02_什么是人格:042 score=0.665 lexical=8%; sources=02_什么是人格.txt |
| t_refuse_similar_desire | 应拒答型 | refuse | FAIL | 检索错-门控 | answerable=True; top=02_什么是人格.txt#02_什么是人格:099 score=0.595 lexical=11%; sources=02_什么是人格.txt |
| t_refuse_chapter5 | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=02_什么是人格.txt#02_什么是人格:045 score=0.576 lexical=7%; sources=01_生命的划分.txt,02_什么是人格.txt |
| t_refuse_kant | 应拒答型 | refuse | PASS | 通过 | answerable=False; top=02_什么是人格.txt#02_什么是人格:006 score=0.555 lexical=30%; sources=02_什么是人格.txt |

## 失败分类统计

- 检索错-召回：4 题
- 检索错-门控：4 题

| ID | 错误分类 | 检索摘要 |
|---|---|---|
| t_fact_para_leisure_stagnation | 检索错-召回 | answerable=True; top=02_什么是人格.txt#02_什么是人格:081 score=0.750 lexical=10%; sources=02_什么是人格.txt |
| t_fact_para_lucian_treasure | 检索错-召回 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:016 score=0.716 lexical=13%; sources=02_什么是人格.txt,03_人能拥有什么.txt |
| t_cross_inheritance_fortune | 检索错-召回 | answerable=True; top=03_人能拥有什么.txt#03_人能拥有什么:013 score=0.934 lexical=5%; sources=03_人能拥有什么.txt |
| t_partial_old_age | 检索错-召回 | answerable=True; top=01_生命的划分.txt#01_生命的划分:020 score=0.649 lexical=5%; sources=01_生命的划分.txt,02_什么是人格.txt |
| t_partial_war | 检索错-门控 | answerable=False; top=02_什么是人格.txt#02_什么是人格:053 score=0.441 lexical=8%; sources=01_生命的划分.txt,02_什么是人格.txt,03_人能拥有什么.txt |
| t_refuse_similar_stoicism | 检索错-门控 | answerable=True; top=02_什么是人格.txt#02_什么是人格:083 score=0.759 lexical=6%; sources=02_什么是人格.txt |
| t_refuse_similar_love | 检索错-门控 | answerable=True; top=02_什么是人格.txt#02_什么是人格:042 score=0.665 lexical=8%; sources=02_什么是人格.txt |
| t_refuse_similar_desire | 检索错-门控 | answerable=True; top=02_什么是人格.txt#02_什么是人格:099 score=0.595 lexical=11%; sources=02_什么是人格.txt |

## 错误分类口径

- 检索错-门控：应拒答的问题被放行，或可答的问题被门控拦截。
- 检索错-召回：期望依据块未进入 top-k，或 must_contain 论点词在命中中缺失。
- 检索错-范围：命中来源不符合 expected_sources / expected_only_chapter。
- 数据错：标注的期望块 id 不存在（切块变化后标注失效），或 metadata 契约破坏。
- 结构：CLI 边界与参数校验逻辑。

索引状态：cache。