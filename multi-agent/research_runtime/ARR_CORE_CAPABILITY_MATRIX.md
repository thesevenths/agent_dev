# ARR Core Capability Matrix

判定口径：IMPLEMENTED=代码路径实现且有真实执行测试；PROTOCOL_ONLY=仅接口；
BLOCKED=依赖/环境/安全条件不足；INCONCLUSIVE=机制实现但效果未证；FAILED=实测不达标。

| # | 能力 | 判定 | 源码 | 测试 |
|---|---|---|---|---|
| 1 | 自主发现研究问题 | IMPLEMENTED（协议）/ INCONCLUSIVE（效果） | `discovery_engine/question_discovery.py:discover_questions` | `test_discovery.py::test_multiple_candidates_dedup_and_rank`；`test_loop.py::TestDiscoveryWiredIntoLoop` |
| 2 | 可证伪假设 | IMPLEMENTED | `discovery_engine/hypothesis.py:build_hypotheses` | `test_discovery.py::test_unfalsifiable_hypothesis_rejected` |
| 3 | 竞争理论区分 | IMPLEMENTED | `discovery_engine/competing_theories.py` | `test_discovery.py::test_distinct_predictions_produce_discriminating_experiment` |
| 4 | 真实实验执行 | IMPLEMENTED（协议）/ BLOCKED（真实引擎） | `director/action_handlers.py:handler_run_experiment` | `test_director.py`；`test_loop.py::TestEvidenceMemoryWiredIntoLoop` |
| 5 | 结果分析/反例/混杂 | IMPLEMENTED（协议） | `scientific_validation.py` | `test_scientific_validation.py`（6） |
| 6 | 新理论生成/修订/验证 | IMPLEMENTED（状态机） | `memory/evidence_memory.py:EvidenceValidator` | `test_evidence_memory.py::TestPromotion` |
| 7 | 可信证据链与记忆 | IMPLEMENTED | `evidence_chain.py`, `memory/evidence_memory.py` | `test_evidence_chain.py`（12，含 7 类篡改） |
| 8 | 记忆改善后续研究 | IMPLEMENTED（检索接入） | `autonomous/loop.py:BM25Retriever` | `test_loop.py::TestDiscoveryWiredIntoLoop` |
| 9 | 递归改进 ARR | IMPLEMENTED（协议）/ INCONCLUSIVE（效果） | `rsi/campaign.py`, `rsi/arr_capability_evaluator.py` | `test_campaign.py::TestP0CIntegration::test_arr_runner...` |
| 10 | 跨任务泛化 | IMPLEMENTED（协议）/ INCONCLUSIVE（效果） | `generalization.py:build_frozen_split` | `test_generalization.py`（6） |
| 11 | 跨领域迁移 | IMPLEMENTED（协议）/ INCONCLUSIVE（效果） | `generalization.py:evaluate_transfer` | `test_generalization.py::TestTransfer` |
| 12 | 独立评价 | IMPLEMENTED（反伪造）/ BLOCKED（真实评审） | `evaluation/capability_report.py`, `evidence_chain.py` | `test_capability_report.py` |
| 13 | ModelSpec 真实边界 | IMPLEMENTED（有限参数化 + DAG） | `models/model_execution.py`, `models/model_spec.py` | `test_model_execution.py`（16） |
| 14 | 状态恢复与预算 | IMPLEMENTED | `autonomous/loop.py` | `test_loop.py::TestFullStateRecovery` |
| 15 | 真实 LLM E2E | BLOCKED | — | LLM_API_KEY 未设置 |
| 16 | 真实 SciNet++ E2E | BLOCKED | — | torch / SCINET_PYTHON 未设置 |
| 17 | RSI 四组真实对照 | INCONCLUSIVE | `rsi/campaign.py` | mock evaluator 仅验证协议 |
| 18 | 隐藏未见任务泛化效果 | INCONCLUSIVE | `rsi/hidden_scorer.py` | 需真实 benchmark |
| 19 | 独立科学评审认证 | INCONCLUSIVE | — | 需专家盲评 |

禁止将 PROTOCOL_ONLY / BLOCKED / INCONCLUSIVE 包装为 PASS。
