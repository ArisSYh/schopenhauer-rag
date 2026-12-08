# 标注变更留档

规则：任何对评估用例标注（expected_chunks / 期望行为 / must_contain 等）的修改都必须记录在此文件，注明原因与是否参与过调参。调参只看 dev 集（`rag_cases.json`）；test 集（`rag_test_cases.json`）只在标注勘误时修改，修改后需复跑一次并同步 `TEST_RESULTS_HELDOUT.md`。

## 2026-12-08（split=test）

| 用例 | 变更 | 原因 |
|---|---|---|
| t_partial_old_age | expected_chunks `02_什么是人格:043` → `02_什么是人格:042` | 数据错：043 块实际内容为「悲惨与痛苦的世界……唯有内在丰富的人才是幸福的」，与老年无关；「当年长老迈……爱情、才智、旅行欲、社交能力都舍弃我们」位于 042。该题此前 FAIL（检索错-召回）部分由错标造成 |

## 2026-12-03（split=dev，历史变更，均发生在 dev/test 冻结之前）

以下五处为评估者自查发现的标注错误，已记录于 `TEST_RESULTS.md` 改进轮次叙述：

| 用例 | 变更 | 原因 |
|---|---|---|
| partial_sports | 补 `02_什么是人格:053` | 遗漏体力类快乐清单块 |
| partial_goethe | 补 `02_什么是人格:040` | 遗漏《诗与真理》证据块 |
| fact_pendulum | 期望块由单块扩为 `02:025-029` | 「钟摆」比喻由整节展开，原期望过窄 |
| cross_inner_outer | 取消强制多章覆盖 | 检索诚实命中单章即为合格证据，原口径过严 |
| refuse_nietzsche | refuse → partial → refuse（往返） | 首次改标是系统拒不掉时的妥协；第六轮人名覆盖检查后规则可可靠拒答，回归 refuse。教训：标注不得向实现妥协 |
