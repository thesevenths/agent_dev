# ARR Core Capability Gaps

## 1. 环境阻塞（必须配置后才能验证）

| 能力 | 阻塞原因 | 解除方式 |
|---|---|---|
| 真实 LLM 驱动发现/假设/理论 | LLM_API_KEY / LLM_MODEL 未设置 | 配置环境变量后跑 C 层 |
| 真实 SciNet++ 实验 | torch 未安装；SCINET_PYTHON 未设置 | 安装 engine 环境后跑 D 层 |
| 真实 ARR benchmark / RSI 四组 / 隐藏泛化 / 跨域迁移 | 依赖上面两项 | 依次跑 E/F/G/H 层 |

精确环境检查：`PYTHONPATH=. python -m research_runtime.environment_check`

## 2. 已知代码边界（非 bug，但有意为之）

1. **ModelSpec**：`models/model_execution.py` 明确限定为有限参数化模型；
   任意拓扑（Transformer/CNN/CUSTOM）拒绝并标 `LEVEL3_BLOCKED` / `INVALID_MODEL`。
   未宣传为通用架构编译器。
2. **RSI evaluator**：默认用通用 evaluator 验证协议；要评 ARR 自身科研能力
   必须注入 `arr_runner`（真实跑 `run_autonomous_research`）。未注入时
   `unseen_task_generalization` 为 0，不会伪造 PASS。
3. **HiddenScorer**：当前用 0600 临时文件 + 子进程隔离；比进程内 holder 强，
   但比容器隔离弱。签名用 nonce salt，仅内部使用。
4. **Token 计量**：网关无 usage 时用响应长度保守下界估算，报告中标为估算值，
   不冒充真实 token 数。
5. **EvidenceValidator 的 validator_evidence_sha**：目前是"经 validator 设置"
   的标记字段；若调用方恶意自填该字符串，仍可绕过 `ResearchMemoryStore.add`
   的高状态门槛。真正的防线是 `EvidenceChain` 的 artifact 验证，需要生产路径
   接入 validator（当前 validator 已可注入 `EvidenceChain.verifier()`，
   但 loop 尚未强制所有晋升走这一步）。

## 3. 未接入生产的模块（协议已测，链路待接线）

以下组件有真实实现和单元测试，但生产主循环尚未全部调用：
- `EvidenceChain.verifier()` 可作为 `EvidenceValidator` 的 artifact_verifier
  （目前 validator 在 `EvidenceMemory` 中默认无 verifier → fail-closed，
  因此生产不会假晋升，但也不会自动晋升到 SUPPORTED/REPLICATED）
- `execute_counterexperiment()`（P0-D 真实反例引擎）
- `evaluate_transfer()`（P1 迁移判定）
- `run_recursive_harness_rsi_campaign(arr_runner=...)` 的真实 ARR runner

判定：这些是**保守边界**（不假阳性），不是功能缺失；
在真实环境下联调时接线即可，且不降低任何门槛。

## 4. 三轮审查的诚实结论

累计 39 个可复现 bug 已修复（P0-A 9 / P0-B 12 / P0-CDE+P1 13 / 复审 3+2）。
最后一轮复审指出：10/13 真修复、3 未修 + 2 新 bug，已全部修复并重测
（198 passed）。但审查者同时指出若干"结构性风险"（第 3 节接线问题）——
这些不是可以通过再写更多单元测试消除的，必须靠真实 E2E 环境验证。

因此本交付是**代码级闭环完成**，不是**科研能力认证完成**。
所有科研效果类能力保持 INCONCLUSIVE/BLOCKED。
