# ARR Core Capability Test Report

HEAD：以 `git rev-parse HEAD` 为准（报告随代码提交，提交哈希自引用不可固化）
执行时间：2026-12-02
工作目录：`E:/agent_dev/multi-agent`

## 环境

- Python interpreter: `C:\Users\safe\.workbuddy\binaries\python\versions\3.13.12\python.exe`（3.13.14）
- pydantic 2.12.5 / pytest 9.2.0 / scipy 1.16.3 / yaml 6.0.3
- torch: **未安装**；CUDA: 不可用
- LLM provider: **未配置**（LLM_API_KEY 未设置）
- SciNet++ engine: **不可达**（SCINET_PYTHON 未设置）

## A. Pure Python unit + P0-A/B/C/D/E integration（已执行）

```bash
cd E:/agent_dev/multi-agent
PYTHONPATH=. python -m pytest \
  research_runtime/protocols/tests \
  research_runtime/director/tests \
  research_runtime/autonomous/tests \
  research_runtime/analysis/tests \
  research_runtime/models/tests \
  research_runtime/memory/tests \
  research_runtime/rsi/tests \
  research_runtime/evaluation/tests \
  research_runtime/discovery_engine/tests \
  research_runtime/generic/tests \
  research_runtime/tests/test_arr_integration.py \
  research_runtime/tests/test_evidence_chain.py \
  research_runtime/tests/test_scientific_validation.py \
  research_runtime/tests/test_generalization.py \
  -q --disable-warnings
```

结果：**198 passed**，0 failed，耗时约 72s。
编译：`PYTHONPATH=. python -m compileall -q research_runtime` → OK。

新增测试文件：
- `discovery_engine/tests/test_discovery.py`（7）
- `memory/tests/test_evidence_memory.py`（24）
- `tests/test_evidence_chain.py`（12，含 7 类篡改）
- `tests/test_scientific_validation.py`（6）
- `tests/test_generalization.py`（6）
- `rsi/tests/test_campaign.py` 新增 `TestP0CIntegration`（3）

## B. ARR Runtime integration（已执行，mock LLM）

包含 `test_loop.py` 全部（生产路径 discovery/memory/state recovery）、
`test_director.py` 全部（16 handler、REJECTED 不执行）、
`test_arr_integration.py`（5，含全链路 mock）。
均计入上述 198 passed。

## C. 真实 LLM + ResearchDirector

**BLOCKED**：`LLM_API_KEY` 未设置。
启动命令（配置后）：
```bash
LLM_API_KEY=<key> LLM_MODEL=<model> PYTHONPATH=. python -m pytest research_runtime/tests/test_real_llm_e2e.py -q
```

## D. 真实 SciNet++ experiment

**BLOCKED**：torch 未安装、SCINET_PYTHON 未设置。
启动命令（配置后）：
```bash
SCINET_PYTHON=<path-to-python-with-torch> PYTHONPATH=. python -m pytest research_runtime/arr07/tests -q
```

## E. 真实 ARR research capability benchmark

**BLOCKED**：依赖 C + D。

## F. RSI 四组真实对照

**BLOCKED**：需 E。当前仅协议级 `test_campaign.py`（29 passed，mock evaluator）。

## G. Hidden unseen-task evaluation

**BLOCKED（效果）**：隔离机制已测（进程隔离、per-(arm,seed)、终局最终版本、
signature），真实隐藏 benchmark 效果需 E。

## H. Cross-domain transfer

**BLOCKED（效果）**：协议已测（baseline 必填、direction-aware、显著性），
真实跨域数据需 E。

## 测试数量一致性说明

历史报告曾出现 132/144，那是不同提交基线的计数；本报告唯一权威数字为
**198 passed**（HEAD 13ef70b8d6516f495f6fa3966d1e955c717b19e9）。
之前提交 32ef58279 为 144 passed，9cab5fe35 为 169 passed，均已递增。
