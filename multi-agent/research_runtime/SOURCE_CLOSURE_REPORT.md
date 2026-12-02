# ARR Source-Level Closure Report

基线：`origin/main` @ `ac628ce28`
修复分支：`fix/arr-source-closure`
测试：**132 passed**（纯 Python 层，零回归）
环境：见 `python -m research_runtime.environment_check` 输出

## 1. 原始问题与修复位置

| 原始问题 | 修复位置 | 结论 |
|---|---|---|
| RSI `improver_sha` 变化即 PASS（假阳性） | `rsi/campaign.py` 判定逻辑重写；`rsi/improver.py` 真版本化 | **已修复** |
| 比较 `promo_score > evo_score`（跨任务集） | `rsi/paired_gate.py` 配对差异 + CI + MME + 回归检查 | **已修复** |
| seed 循环内更新 harness（版本污染） | `campaign.py` generation 外层、seed 内层，每代冻结一次 | **已修复** |
| Improver 只改 hash 不改 callable | `ImproverSpec` 内容派生 hash + `build_strategy` 行为化 | **已修复** |
| 隐藏测试仅靠私有变量隔离 | `_HiddenHolder` 不透明持有 + 揭盲账本 + 每 arm 一次 + repr 无内容 | **已修复** |
| 9 个行动 no-op 记 EXECUTED | `director/action_handlers.py` 16 个真实 handler；`action_runtime.py` 无 None 回退 | **已修复** |
| LLM reasoning 当 analysis 进下一轮 | `autonomous/loop.py` 真实 analysis artifact 进 DecisionContext | **已修复** |
| 两套 ResearchMemory 并行 | loop 用 `ResearchMemoryStore` 单写；旧 JSONL 仅兼容读 | **已修复** |
| 用 evidence 文件数代替逐条解析 | `resolve_evidence_references()` 校验存在/hash/可解析/关联 | **已修复** |
| ModelSpec 未接引擎 | `models/model_execution.py` → 真实 `run_scinet_experiment` | **已接通**；E2E 环境阻塞 |
| Token/wall-clock 预算未累计 | loop 累计 5 类预算 + `budget_ledger.jsonl` 持久化 | **已修复** |
| EvaluationContract 可变 | `ConfigDict(frozen=True)` + 递归 nested proposed_changes 拒绝 + 评价入口核验 SHA | **已修复** |

## 2. Action Handler 映射（16/16 真实执行）

| 行动 | Handler | 真实产物 |
|---|---|---|
| DISCOVER_QUESTION | `handler_discover_question` | ResearchQuestion 实体 |
| REVIEW_LITERATURE | `handler_review_literature` | Citation（须有 sources） |
| FORM_HYPOTHESIS | `handler_form_hypothesis` | Hypothesis（须可证伪） |
| FORM_COMPETING_THEORIES | `handler_form_competing_theories` | Theory（须不同预测） |
| DESIGN_EXPERIMENT | `handler_design_experiment` | ExperimentPlan（来自 experiment_design） |
| RUN_EXPERIMENT | `handler_run_experiment` | ExperimentResult（须 metrics） |
| ANALYZE_RESULTS | `handler_analyze_results` | Analysis（须 summary/supported/limitations） |
| SEARCH_COUNTEREXAMPLE | `handler_search_counterexample` | Counterexample（须可执行实验） |
| ANALYZE_CONFOUNDERS | `handler_analyze_confounders` | ConfounderAnalysis（须控制实验） |
| REVISE_THEORY | `handler_revise_theory` | TheoryRevision（版本化） |
| DISCOVER_NEW_THEORY | `handler_discover_new_theory` | Theory（须区分性预测） |
| VERIFY_FINDING | `handler_verify_finding` | Verification（须独立评价） |
| TRANSFER_TO_NEW_DOMAIN | `handler_transfer_to_new_domain` | TransferResult（目标引擎） |
| IMPROVE_RESEARCH_METHOD | `handler_improve_research_method` | HarnessCandidate（版本化） |
| REVISE_OBJECTIVE | `handler_revise_objective` | ObjectiveRevisionProposal（PROPOSED） |
| STOP_RESEARCH | `handler_stop_research` | StopDecision（原因+剩余预算） |

`EXECUTED` 现在要求 handler 返回**真实存在的 artifact 路径**；否则 FAILED。
缺能力 → ACTION_UNAVAILABLE。无 handler → 构造时抛错。

## 3. Autonomous Loop 实际调用链

```
prompt → ObjectiveSpec(冻结 contract)
while budget:
  ResearchMemoryStore.retrieve() + LegacyMemoryReader(只读兼容)
  resolve_evidence_references() 逐条校验 → evidence_gaps
  DecisionContext(analysis_results / theory_changes / conflicts / gaps)
  ResearchDirector.decide() → ResearchDecision
  validate_decision()（含嵌套 forbidden keys 递归扫描）
  ActionRuntime.execute() → 16 真实 handler → artifact
  ResearchState.apply(artifact) → 下一轮可见
  budget_ledger.jsonl（actions/experiments/tokens/wall-clock/compute）
independent_evaluator（入口核验 contract SHA）
```

## 4. RSI 四组真实区别

- **STATIC_BASELINE**：harness 与 improver 均冻结。
- **MEMORY_ONLY**：harness 冻结，experiences 通过 `_order_tasks` **真实重排**下一轮任务队列。
- **HARNESS_OPTIMIZATION**：harness 可晋级，improver 策略冻结。
- **RECURSIVE_RSI**：harness 与 improver spec 都可版本化晋级，子节点在独立 evolution tasks 上验证。

判定：`RECURSIVE_IMPROVER_IMPROVEMENT = PASS` 仅当有 ≥2 个**真实策略变化**版本、
各自在独立任务有效、且 RECURSIVE_RSI 终点隐藏集优于 baseline。否则
`STRATEGY_CHANGED` / `HARNESS_OPTIMIZATION_VALIDATED` / `INCONCLUSIVE` 分别报告。

## 5. 测试与反例

测试：**132 passed**（`PYTHONPATH=. python -m pytest ...`，见 environment_check A 层命令）。

§9.3 三个反例测试全部落地于 `rsi/tests/test_campaign.py`：
1. 三个不同 improver hash 但同一 callable → `INCONCLUSIVE` + `STRATEGY_CHANGED=NO_CHANGE`
2. 策略变化但性能不提升 → 不能 PASS
3. harness 得分提升但 improver 能力未提升 → 分开报告，递归判定 INCONCLUSIVE

## 6. 环境阻塞（非代码缺陷）

`python -m research_runtime.environment_check` 实测：
- Python 3.13.14 / pydantic 2.12.5 / pytest 9.2.0 / scipy 1.16.3 / yaml 6.0.3 ✓
- **torch 未安装** → B 层（ARR-07/SciNet++ 测试）BLOCKED
- **SCINET_PYTHON 未设置** → 真实引擎训练/新模型结构训练 BLOCKED
- **LLM_API_KEY 未设置** → C 层真实 LLM E2E BLOCKED
- D 层 RSI campaign 用注入的确定性 evaluator 验证协议，非真实科学结论

按任务书 §9.4：未运行的 E2E **不写成通过**。

## 6.1 自查阶段发现的 8 个 bug 及修复（第二轮）

首轮 132 passed 后做了独立批判性审查，发现"测试全绿但逻辑仍错"的 8 处，
已全部修复并补回归测试（现 140 passed）：

| # | 严重性 | 问题 | 修复 |
|---|---|---|---|
| 1 | P0 | `StrategyEvaluation.passed` 用 `n_effective >= seeds//2` 且 MME/CI 硬编码、未参与判断 → 1/3 seed、1e-4 增益可判 PASS | child 评估复用同一 `paired_promotion_gate`（MME/CI/seed 门槛统一） |
| 2 | P0 | 隐藏集 verdict 用裸 `arm_mean > base_mean`，1e-9 增益即 `HARNESS_OPTIMIZATION_VALIDATED=PASS` | 每 (arm, seed) 独立揭盲 + 对 baseline 同 seed 配对 gate 判定 |
| 3 | P0 | 默认 `ImproverSpec()` 无规则 → candidate == frozen → 递归默认路径不可达 | 默认给 `experience_context` 规则；补测试验证"够 MME 时可演化、不够时不演化" |
| 4 | P1 | wall-clock 计时从 decide() 之后开始，LLM 耗时不计入 → 预算实质不设防 | 计时移到 decide() 之前 |
| 5 | P1 | 被 REJECTED 的实验仍扣 `used_experiments`，挤掉后续合法实验 | 只对 EXECUTED/FAILED 扣配额；execute 前加硬预算预判 |
| 6 | P1 | `resolved_evidence_count` 用文件数，损坏文件也满足 min_evidence | 改用 `resolve_evidence_references()` 返回的可验证数 |
| 7 | P1 | `assert_frozen_contract(contract, contract.sha256)` 恒真 | 委托创建时保存基准 SHA，评价时用基准核验 |
| 8 | P2 | 集成测试夹具 hash 口径与生产不一致（测试通过但证据被判篡改） | 统一用 `evidence_hash.seal_with_hash` + `canonical_bytes` |

另在自查中发现并修复（首轮审查未列）：
- 证据哈希链断裂：ActionRuntime 先写盘后加 hash → 磁盘文件没有 hash 字段 →
  reader 静默跳过校验。改为先 seal 再写，并用 `evidence_hash.py` 统一
  writer/reader 的 `json.dumps` 口径（`separators=(",",":")`）。补
  "writer→reader 闭环"与"篡改检测"测试。
- RSI 配对样本伪造：1 task × 3 seeds 时 `zip` 只产生 1 样本，fallback 用
  `%` 复制成 3 个"独立"样本。改为 (task, seed) 笛卡尔积真配对 +
  `distinct_seeds >= min_seeds` 硬门槛。

## 7. 能力判定

| 能力 | 判定 |
|---|---|
| ENGINEERING_COMPLETE | PASS（132 测试 + 全链路打通） |
| RESEARCH_WORKFLOW_OPERATIONAL | PASS（协议层闭环，mock 验证） |
| SCIENTIFIC_JUDGMENT_VALIDATED | INCONCLUSIVE（无独立专家盲评） |
| RESEARCH_MEMORY_VALIDATED | INCONCLUSIVE（消融实验未完成） |
| ADVERSARIAL_ANALYSIS_VALIDATED | INCONCLUSIVE（无真实 LLM + 反例注入 E2E） |
| NEW_QUESTION_DISCOVERY_VALIDATED | INCONCLUSIVE |
| NEW_THEORY_DISCOVERY_VALIDATED | INCONCLUSIVE |
| RECURSIVE_HARNESS_IMPROVEMENT_VALIDATED | INCONCLUSIVE（无多代真实对照） |
| CROSS_TASK_GENERALIZATION_VALIDATED | INCONCLUSIVE |
| CROSS_DOMAIN_TRANSFER_VALIDATED | INCONCLUSIVE |
| EXTERNAL_VALIDATION | BLOCKED（环境） |

## 8. 未解决问题

1. 真实 LLM + SciNet++ E2E 需在配置环境后执行（B/C 层）。
2. Level 3 CUSTOM 模块仍为 `LEVEL3_BLOCKED`（需真沙箱）。
3. MEMORY_ONLY 的经验重排基于 harness 晋级状态，非实验层的失败分类；
   更细的失败语义需在真实 E2E 中补全。
4. Token 计数为响应长度保守下界，若网关提供 usage 应接入精确值。
5. RSI PASS 需 ≥2 个有效策略版本 + 终点隐藏提升；house mock 不满足即是
   有意的保守设计，非缺陷。
