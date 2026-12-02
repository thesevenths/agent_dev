# 主审计员自主发现（冻结基线后，未修改生产源码）

基线 HEAD：`fece08c9f4f906ce1a9cba3a6fddc14563e1ba1c`
基线 manifest 已生成（8 个 JSON，见研究运行时目录）。

## 自主确认的缺陷（待与三个并行审计 Agent 结果合并）

### P0-I 预算账本无完整性链（确认）
- `autonomous/loop.py:382-397`：恢复时逐行 `json.loads` 后**直接赋值** used_*，
  不校验 hash 链、不校验单调性、不校验 objective/contract/state hash/evidence ledger/decision sequence。
- `autonomous/loop.py:628-641`：账本行无 `sha256`/`prev_sha256`，可任意篡改或插入行。
- `autonomous/loop.py:515`：token 用响应长度估算（`len(raw)//4`），非真实计量。
- 对比：`loop_budget_ledger.py` 有 DB-backed reserve/consume + config_sha，主 loop 未使用。
- 绕过：编辑 budget_ledger.jsonl 最后一行为全 0 → 预算重置；或插入伪造行。

### P0-J 理论修订依赖文本反例（确认）
- `director/action_handlers.py:325-344`：`handler_revise_theory` 调用
  `generate_counterexample(...)`（LLM 现场生成文本），直接 `revise_theory()`。
- 不引用已存在的 counterexample candidate / 真实执行记录 / 原始数据 / 独立验证 / hypothesis ID。
- 违反任务书 §12：未执行反例实验时只允许 PROPOSED 修订提案。

### P0-C REPLICATED 非真双链（确认）
- `evidence_chain.py:306-312`：REPLICATED 只检查 verification_record 4 个字段非空 +
  不同 experiment_id。无第二条独立 run/raw/manifest/代码/配置/dataset/split/seeds/evaluator/重算 metrics。
- `memory/evidence_memory.py:143-154` 同样只查 4 字段。
- `verification_record` 的生产点只有 `loop.py:553` 从 engine 输出直接透传——无生成器产生真独立链。
- 绕过：engine 返回 `verification_record={independent:True, evaluator_id:"x",
  verification_experiment_id:"other", result_hash:"fake"}` → 可晋升 REPLICATED。

### P0-D overrides 无 allowlist（确认）
- `director/action_runtime.py:83-84`：`self.handlers.update(overrides)` 接受任意 callable。
- 测试/调用方可替换任意 action handler 为假 handler 并产生 EXECUTED。
- 任务书 §6.7 要求严格 allowlist。

### P0-D 能力评价死代码（确认）
- `evaluate_capability()` 在生产代码中零调用（只在 tests）。
- 科研能力评价事实由别的路径产生，真正的 verifier-based 判定未被主循环使用。

### P0-G 统计 PASS 阈值可疑（待 Agent 2 确认）
- `rsi/campaign.py:577`：`result.verdicts[arm] = "PASS" if arm_mean > 0 else ...`
  —— 仅均值 >0 即 PASS，无 MME/CI/统计检验。
- `STATUS_PRODUCERS.json` 共 27 个 PASS 生产点，需逐一判定。

### P0-E 隐藏任务从未传给 ARR（确认，重大）
- `rsi/campaign.py:497`：`arr_runner(final_harness, seed, arm)` —— 只传 harness/seed/arm，
  **完全不传 hidden task**。ARR 无法在隐藏任务上做问题发现/假设/理论/实验。
- `rsi/hidden_scorer.py:37-44`：隐藏评分器只做 `metrics[key] >= threshold`，
  即任务书 §7 明令禁止的"只比较 capability score 和 metric threshold"。
- 生产路径 `arr_runner=None` 时能力 verdict 被强制 INCONCLUSIVE，说明隐藏评估
  从未真正发生（这是诚实的 BLOCKED，但"隐藏任务真评估"能力实际缺失）。
- 要求：重构为受控 ARR Runner 接收隐藏任务（不含答案/评分标准），ARR 完成全流程，
  独立评分器读取真实结果评分。

### P0-F evaluate_capability 死代码（确认）
- 生产代码零调用，能力判定未走 verifier-based 路径。

## 审计方法说明
- 基线冻结脚本 `audit_baseline.py` 用 AST 提取真实 import/call 边（1397 条），
  不是按类名/docstring 推断。
- 状态索引扫描 372 个生产文件的字面量赋值/比较，供逐状态追踪。
- 所有结论附 `文件:行号`，绕过路径可复现。

## 并行审计 Agent 2 结果：RSI/统计/迁移 22 个确认 P0（已复现）

来源：general-purpose-2（6m26s，只读+系统临时目录复现脚本）

### P0-E 隐藏集/Runner（6）
- E-1 隐藏集退化为 capability 阈值比较，隐藏任务从未交 ARR Runner（hidden_scorer.py:26-49；campaign.py:486-512）
- E-2 arr_runner 任意注入，假 runner 即可拿 capability PASS（campaign.py:223,495-500,656-666）
- E-3 GT 隔离硬编码 True（arr04/05/emb_rsi_01/02/capability_03 共 7+ 处）直接进入 integrity PASS
- E-4 工程/完整性裁定用布尔标志与字段存在性（arr_emb_rsi_01/evaluation.py:89-91 等）
- E-5 arr_emb_rsi_01 candidate 控制器就是 oracle（diagnosis.py:51-71,149-195；干预逐字节相同）——因果比较重言化
- E-6 ARR-03 transfer arm 被注入 GT/Oracle 答案（campaign.py:78-99；knowledge.py:36-49）

### P0-F Capability Evaluator（4）
- F-1 12 项科学指标全是结构/计数字段（arr_capability_evaluator.py:67-148）
- F-2 未测指标进入 overall 并被隐藏集阈值利用（:40-42,148；campaign.py:507-508）
- F-3 引用有效性用字符串前缀/计数判定（arr_research_capability_03/evaluation.py:73-93）
- F-4 干预/工程 verdict 用布尔替代统计（arr_emb_rsi_01/evaluation.py:100-101,117-119）

### P0-G 统计（8，已复现）
- G-1 相关 task-seed 当独立样本，翻转结论（paired_gate.py:88-101；campaign.py:310-329,404-418）——已验证 3task×3seed n=9 PROMOTE vs 正确聚合 n=3 REJECT
- G-2 无多重比较校正（campaign.py:570-593,621-651）
- G-3 无冻结 prereg（campaign.py:52-74；paired_gate.py:46-58）
- G-4 n=3 用 z=1.96 而非 t(2)=4.303 假 CONFIRMED（generic/research_contract.py:125-143；arr07/multiseed_validation.py:49-55）——已验证
- G-5 seed 当独立单元越过 min_units（arr_emb_rsi_01/runner.py:237；prereg.py:24,44）——已验证 n=3→INC, n=6→PASS
- G-6 causal_stats 缺失当0/固定z/未实现 Holm（arr_emb_rsi_01/evaluation.py:67-80）
- G-7 transfer 忽略 vs_random 且不查 min_units（arr_research_capability_03/evaluation.py:138-149）——已验证 n=2 且差于 random 仍 PASS
- G-8 post-hoc power 循环论证（harness_rsi/statistics_v2.py:180-208,239-240）

### P0-H 跨领域迁移（4，已复现）
- H-1 默认 seeds 数组代替真实逐 seed 执行（generalization.py:102-157）——已验证任意 dict 得 PASS
- H-2 applicability_match=True 布尔直接代替验证（generalization.py:120-123）
- H-3 Director 把 LLM 生成的 applicability_match 布尔传给 evaluator（action_handlers.py:377-406,403）
- H-4 硬编码 applicability_match:0.85 进入 M3 PASS 门（arr05/tracks.py:342；statistics.py:168）

## 并行审计 Agent 1 结果：执行凭证/状态机 16 个确认 P0（全部实测 PoC）

来源：general-purpose-1（7m36s，系统临时目录 audit_poc.py 实测）

PoC 实测输出：
```
verify(纯dict伪造证据链) -> True
recompute_metrics(metrics+values) -> {'mse': 1e-06}  # 回显自报值
同一 manifest 跨 claim(Q1/H1, Q2/H2) 复用 -> 均 True
篡改 manifest+raw_data 并重算 seal -> True
add() 任意 validator_evidence_sha -> SUPPORTED/REPLICATED 成功
reload 篡改 JSONL -> REPLICATED | TAMPERED AFTER PERSIST | confidence=1.0
M7 ledger reload 接受伪造 event -> integrity=False 但已入 records
chain verify(REPLICATED) -> True  # 4字段全是垃圾字符串
injected override -> EXECUTED
validate_decision(RUN_EXPERIMENT without plan) -> PASSED
```

- A-1 普通 dict 自报全部执行身份即获可信链（evidence_chain.py:101-168）
- A-2 metrics 由自报值回显，无冻结 evaluator 重算（:206-226,287-298）
- A-3 冻结契约 SHA 来自可外部控制的 options，默认空跳过（loop.py:375-379）
- A-4 证据链不绑定 objective/question/hypothesis/theory，跨记录复用（:26-47,300-303,327-346）
- B-1 add() 任意字符串即可写 SUPPORTED/REPLICATED（research_memory.py:122-136）
- B-2 JSONL reload 不验证完整性链，历史可篡改（:113-120）
- B-3 M7 verified memory reload 不校验 hash chain（discovery/memory/verified.py:101-110,131-144）
- B-4 validator_evidence_sha 是自报事实哈希，跨记录/实验重用（evidence_memory.py:167-168,211-229）
- C-1 REPLICATED 只需 4 个非空字符串（evidence_memory.py:143-154）
- C-2 EvidenceChain REPLICATED 同样浅检查（evidence_chain.py:305-315）
- C-3 ClaimEvidenceGraph 转 REPLICATED 无需 REPLICATES 边（discovery/knowledge/graph.py:202-229,248-263）
- C-4 状态晋升无统计功效门槛（evidence_memory.py:116-168）
- C-5 VerifiedResearchMemory.promote() 可任意指定 REPLICATED（verified.py:247-258）
- D-1 overrides 无 allowlist，注入任意函数即 EXECUTED（action_runtime.py:80-84）
- D-2 artifact 存在性不绑定 decision_id/evidence_dir（:166-173,226-242）
- D-3 requires_approved_plan 是死元数据（research_decision.py:74,158-236）

### 根本信任模型缺陷（跨 Agent 共识）
所有"验证"都是自证闭环：seal 用公开函数自算（可同时篡改两侧重算）、
metrics 从自报值回显、凭证是自报事实哈希、因果结论来自注入 GT。
纯软件内无法建立真正信任锚——需外部信任根（服务端签名/HSM/进程身份/单调递增计数器）。
因此修复分两类：
- **可纯软件修复**：状态机凭证绑定、哈希链、双链校验、action 契约、统计功效、GT 泄漏降级
- **需外部信任根**：A-1/A-2/A-P1 的真执行身份与 seal 信任锚 → 无信任根时诚实 BLOCKED，降级为 INCONCLUSIVE，绝不假装 PASS
