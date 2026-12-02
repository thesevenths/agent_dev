# ARR Core Capability Closure Report

分支：`fix/arr-core-capability-closure`
HEAD：以 `git rev-parse HEAD` 为准（报告随代码提交，提交哈希自引用不可固化）（40 位）
基线：`origin/main = 32ef582794253ad8f2a5c57472c377d82a8447e1`
状态：**停在独立分支，未 merge main，未创建 PR**

## 1. 完成的功能

| 模块 | 实现位置 | 状态 |
|---|---|---|
| P0-A 问题发现/假设/竞争理论 | `discovery_engine/`（question_discovery.py, hypothesis.py, competing_theories.py, handlers.py, context.py） | IMPLEMENTED |
| P0-B Evidence Memory | `memory/evidence_memory.py`（ExperimentFact, EvidenceValidator, BM25Retriever, EvidenceMemory） | IMPLEMENTED |
| P0-C ARR RSI | `rsi/arr_capability_evaluator.py`, `rsi/hidden_scorer.py`, `rsi/campaign.py` | IMPLEMENTED（协议层） |
| P0-D 反例/混杂/理论验证 | `scientific_validation.py` | IMPLEMENTED（协议层） |
| P0-E 证据链与独立验证 | `evidence_chain.py`, `director/action_handlers.py`, `memory/research_memory.py` | IMPLEMENTED |
| P1 泛化/迁移/ModelSpec/恢复 | `generalization.py`, `models/model_spec.py`, `autonomous/loop.py` | IMPLEMENTED（协议层） |

## 2. 关键链路（源码证据）

- 问题发现：`loop.py` 默认注入 `DISCOVERY_HANDLERS` + `DiscoveryContext`；
  无 literature/memory → `ACTION_UNAVAILABLE`；报告候选经去重/冲突/排序后
  由 `ResearchState.apply` 写入 `analysis_results`，下一轮 Director 可见。
- 证据记忆：`handler_run_experiment` 保留 engine 全部 provenance；
  `loop.py` 构造 `ExperimentFact`（完整字段）写入 `ResearchMemoryStore`；
  `EvidenceValidator` fail-closed（无 artifact verifier 拒绝一切升级），
  `ResearchMemoryStore.add` 要求 `validator_evidence_sha`，origin 字符串不能升级。
- 证据链：`EvidenceChain.verify()` 12 项逐项验证；manifest 必须 sealed；
  raw data 必须在 raw_dir 内；metrics 从 raw 复算；7 种篡改测试 fail-closed。
- RSI：`HiddenScorer` 0600 临时文件 + 子进程评分，只回传 score/signature；
  终局评估**最终晋级 harness**；因果归因比较 RSI vs HARNESS_OPTIMIZATION；
  `arr_runner` 可注入真实 ARR 主流程产生 12 项能力指标。
- 反例：`execute_counterexperiment` 必须真实 engine + primary_metric +
  direction 才判 CONFIRMED，verdict 驱动 `decide_next_action` 改下次决策。

## 3. 审查与 Bug 修复

三轮独立批判性审查（每模块完成后立即审查，不等最后）：
- P0-A 审查：9 个 bug（含"新模块是死代码"）→ 全修
- P0-B 审查：12 个 bug（含"raw_data_hash 用决策哈希顶替"）→ 全修
- P0-C/D/E/P1 审查：13 个 bug（含"隐藏集只评 seed=3"、"manifest 空字段绕过"）→ 全修
- 复审残留：3 个未修 + 2 个新 bug（transfer metric、REPLICATED schema、
  record 归因、测试改松）→ 全修，严格 PASS 可达性测试恢复

累计修复 **39 个**可复现 bug，每轮都用独立复现脚本验证，不只看测试变绿。

## 4. 测试

`198 passed`，`compileall` 通过。分层与命令详见
`ARR_CORE_CAPABILITY_TEST_REPORT.md`。

## 5. 环境阻塞（非代码缺陷）

- torch 未安装；SCINET_PYTHON 未设置 → 真实 SciNet++ 实验 BLOCKED
- LLM_API_KEY 未设置 → 真实 LLM E2E BLOCKED
- 因此：所有"科研效果"类能力仍为 INCONCLUSIVE，不用 mock 冒充真实 E2E。

## 6. 能力判定（诚实）

| 能力 | 判定 |
|---|---|
| 代码级发现/假设/理论/实验/证据/记忆闭环 | IMPLEMENTED |
| RSI 隐藏集隔离与统计判定协议 | IMPLEMENTED |
| 证据链 fail-closed 与篡改检测 | IMPLEMENTED |
| 跨任务泛化/迁移/ModelSpec 边界/状态恢复协议 | IMPLEMENTED |
| 真实 LLM 驱动的发现质量 | BLOCKED（环境） |
| 真实 SciNet++ 实验执行 | BLOCKED（环境） |
| RSI 四组真实对照实验 | INCONCLUSIVE（需真实环境） |
| 隐藏未见任务泛化效果 | INCONCLUSIVE |
| 跨领域迁移真实增益 | INCONCLUSIVE |
| 独立科学评审认证 | INCONCLUSIVE |

代码实现完成 ≠ 科研效果认证。
