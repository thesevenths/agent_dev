# ARR Autonomous Scientific Research — 实现说明

本文件描述在 `feature/arr-autonomous-scientific-research-rsi` 分支上新增的
自主科研能力扩展。**8 个全新模块，零修改既有生产模块**；旧 ARR-07、
SciNet++ backend、Harness RSI 自动升级/回滚、Frozen Core 均保持原样。

## 1. 设计原则

1. **LLM 决定下一步做什么，Runtime 决定能不能做、怎么做。**
   `ResearchDirector.decide()` 每轮从 16 种行动中选一个；没有固定阶段转移。
2. **不可把工程完成当成科学能力证明。**
   11 项能力独立判定 PASS/FAIL/INCONCLUSIVE/BLOCKED；scientific PASS 必须
   有真实证据引用 + 独立评审。
3. **LLM 不能改自己的评分标准。**
   `EvaluationContract` 在创建时冻结并哈希；任何含 `thresholds` /
   `hidden_test_case_ids` 的 decision 被拒绝。
4. **不可用能力显式返回 `ACTION_UNAVAILABLE`，不伪装成功。**
5. **LLM 自评（`reasoning`）只进审计日志，永不写入证据数据。**

## 2. 新增模块

| 模块 | 职责 | 关键不变量 |
|---|---|---|
| `protocols/` | `ObjectiveSpec` / `ResearchDecision`（16 行动） | 目标修订留历史不覆盖；冻结评价契约 |
| `director/` | `decide()` + `ActionRuntime.execute()` | 执行 LLM 实际选的行动；拒绝不伪装 |
| `autonomous/` | `run_autonomous_research(prompt, budget, options)` | `while budget` 循环；无预设阶段 |
| `analysis/` | 反例 / 混淆因素 / 理论版本化修订 | 反例必须含可执行实验；理论只追加 |
| `models/` | `ModelSpec` / `ExperimentSpecV2` / 严格校验 | 结构合法 ≠ 科学有效；CUSTOM 需沙箱 |
| `memory/` | 12 实体 / 8 态知识 / 证据溯源 / 冲突检测 | 无 `VERIFIED` 态；LLM 自评不可晋升 |
| `rsi/` | 四组多代 RSI campaign | 隐藏测试集仅终局可查；执行分涨 ≠ 递归提升 |
| `evaluation/` | 11 项能力独立判定 | 工程 PASS 不覆盖科研未验证 |

## 3. 使用

```python
from research_runtime.autonomous import run_autonomous_research
from research_runtime.protocols import ResourceBudget

result = run_autonomous_research(
    "研究 JEPA 世界模型是否提升机器人长时序预测；自主查文献、提假设、找反例、跨任务验证",
    budget=ResourceBudget(max_actions=50, max_experiments=20),
    options={"objective_id": "jepa_robot", "domain": "world_models"},
    workdir="experiments/autonomous/jepa_robot",
)
print(result.evaluation)  # INCONCLUSIVE until independent review
```

`generate` 可注入真实 LLM（默认从 `LLM_*` 环境变量构建）或 Mock（测试用）。
`options["capabilities"]` 注入引擎/文献/沙箱/LLM 等执行器；未注入的能力
在 LLM 选择时返回 `ACTION_UNAVAILABLE`。

## 4. 验证

```bash
# 新增模块全套测试（无需网络/无需真实 LLM）
PYTHONPATH=. python -m pytest \
  research_runtime/protocols/tests \
  research_runtime/director/tests \
  research_runtime/autonomous/tests \
  research_runtime/analysis/tests \
  research_runtime/models/tests \
  research_runtime/memory/tests \
  research_runtime/rsi/tests \
  research_runtime/evaluation/tests \
  research_runtime/tests/test_arr_integration.py -q
```

预期：**95 passed**（86 单元 + 5 集成 + 4 既有基线，实际以运行输出为准）。

真实 LLM + 真实 SciNet++ 引擎的端到端科研验证是**独立、显式启用的**，
不随单元测试自动运行——它需要 `LLM_API_KEY` 与带 torch 的 Python 环境。

## 5. 诚实边界

- 本扩展证明的是**工程能力**（协议、决策、执行、证据、审计、评价的闭环），
  不是"自主科研能力已验证"。
- `SCIENTIFIC_JUDGMENT` / `RESEARCH_MEMORY` / `RECURSIVE_RSI` 等能力
  在独立专家盲评和完整统计功效达标前，一律 `INCONCLUSIVE`。
- 项目历史 `ARR_CAPABILITY_FINAL_REPORT.md` 的三大能力 `INCONCLUSIVE`
  判定未被本扩展推翻；本扩展修复的是仪器（行动空间、指标语义、哈希覆盖、
  隐藏测试隔离），不是宣布成功。
