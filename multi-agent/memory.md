# multi-agent 记忆系统说明

multi-agent 采用分层记忆架构，按作用域和生命周期分为三层：短期原文、本轮要点、长期记忆。三者职责分离，分别服务于崩溃续跑、跨步上下文传递和跨会话个性化。

- 实现模块：`longterm.py`、`summary.py`、`compress.py`、`graph.py`、`supervisor.py`、`agents.py`、`state.py`
- 存储位置：
  - 短期原文：`.langgraph_api/*.pckl`（平台模式）或 `memory/checkpoints.sqlite`（直接运行模式）
  - 本轮要点：`log/<thread>_summary.md`
  - 长期记忆：`memory/longterm.db`

---

## 1. 三层记忆

### 1.1 短期原文（会话内，全量）

保存会话内的完整消息序列，包括用户原话、工具返回的原始输出和 agent 的答复，不做提炼。

- **存储位置**
  - `langgraph dev / up` 模式：`.langgraph_api/.langgraph_checkpoint.{1,2,3}.pckl`，结构为 `(thread_id, checkpoint_ns, channel, version) → msgpack(Checkpoint)`（`graph.py:161-169`）。
  - 直接 `python agent.py` 模式：`memory/checkpoints.sqlite`，由 SqliteSaver 写入（`graph.py:166-170`）。
- **写入时机**：每个图节点执行后写入一次 state 快照，随对话推进不断累积。
- **内容形态**：HumanMessage 用户原文、ToolMessage 原始 JSON、AIMessage 中间推理与最终答复（含 `AS_OF` 时间标记、数值结论等），均原样保留。
- **读取时机**：同一 thread 续跑时按 `thread_id` 从持久化层读回最新快照（`graph.py:183-187`），据此恢复上下文，避免重复执行已完成的步骤。

### 1.2 本轮要点 checklist（会话内，提炼）

将已完成步骤的产出压缩为要点清单，作为下游 agent 的跨步交接信息。

- **存储位置**：`log/<thread>_summary.md`，同时写入 state 字段 `plan_summary`（`state.py:33`）。
- **写入时机**：每完成一步，由 `_summarize_observations` 增量滚动合并（`summary.py:100-208`）；无新增产出时直接复用已有摘要，不调用 LLM。
- **内容形态**：记录各步完成事项、关键数值、落盘文件绝对路径和结论，例如：
  ```
  - XTX Markets Investigation: Persisted Raw Data: tmp\xtx_careers.html ...
  - Downstream Action: Agents MUST parse these HTML files ... Do not re-crawl these URLs.
  ```
- **读取时机**：派发给下一子 agent 时作为上下文注入（`agents.py:623-627`），用于告知上游进度与数据位置。

### 1.3 长期记忆（跨会话，向量化）

沉淀用户的稳定画像与偏好，供后续会话个性化使用。

- **存储位置**：`memory/longterm.db`，SQLite 单表 `memories`，含 `type`、`text`、`tags`、`importance`、时间戳等列；embedding 以 float32 BLOB 存储，召回时用 numpy 计算余弦相似度（`longterm.py:71-88, 166-178`）。
- **写入时机**：每次 run 走到 FINISH 时调用 `extract_and_remember_from_run`（`supervisor.py:40-44, 393, 483`），由一次 LLM 调用蒸馏出 0-5 条记忆。触发点有两个：所有步骤完成（`supervisor.py:366-393`）或再规划 LLM 显式早停（`supervisor.py:471-483`）。FINISH 表示一次 run（一次用户提交）结束，不代表 thread/session 结束——系统不判定 session 结束；同线程"接着聊"的每次新提交都是新 run，都会触发蒸馏。有失败步且终局对账决定追加重试时不抽取（`supervisor.py:376-380`），避免半成品入库。
- **写入内容**：只保留跨会话仍成立的稳定信息，按 `profile`（用户画像）、`preference`（偏好）、`decision`（决策及理由）、`fact`（稳定事实）四类归档；本轮任务数据（数字、路径、URL、时间戳、一次性结果）被排除，留在 log 与 tmp。例如：
  - `preference`：`User requires strict compliance in financial reports, including labeling undisclosed motives as 'Undisclosed'...`
  - `profile`：`User is interested in US stock market analysis, specifically the Nasdaq 100 index...`
  - `decision`：`When specific institutional data is unavailable, the assistant should clarify data limitations... instead of fabricating names.`
- **读取时机**：每轮图入口 `run_start` 按当前 query 召回 top-k（默认 5 条，预算 1600 字符，最低余弦 0.25，`graph.py:81-105`），结果写入 `state.recalled_memory`，随后注入 supervisor 首轮规划（`supervisor.py:542-550`）和每个子 agent（`agents.py:615-622`）。
- **召回日志格式**：
  ```
  [longterm] recalled N memory(ies) via vector for query '<用户原话>':
  - (0.72) [preference] The user prefers detailed, structured answers in Chinese...
  ```
  括号内为余弦相似度。召回在每个入口无条件执行，不预先判断当前问题是否需要记忆。

---

## 2. 数据流

### 2.1 写入侧

```mermaid
flowchart LR
    A[用户发言 + 工具输出] -->|每个节点执行后| B[(checkpoint 原文<br/>.langgraph_api/*.pckl)]
    A -->|每完成一步| C[要点 checklist<br/>log/*_summary.md]
    F[FINISH] -->|1次LLM蒸馏 0-5条| D{只留跨会话稳定项<br/>画像/偏好/决策/事实}
    D -->|embedding v4 dim1024| E[(longterm.db<br/>SQLite + 向量BLOB)]
    D -.->|排除: 本轮数字/路径/一次性结果| X[留在 log 与 tmp]
```

### 2.2 读取侧（下一轮 / 新会话）

```mermaid
flowchart LR
    Q[用户新 query] --> S[run_start 入口]
    S -->|按 thread_id 读回| B[(checkpoint 原文)]
    S -->|query 转 embedding 召回 top-k| E[(longterm.db)]
    E -->|recalled_memory 写入 state| R[相似度排序 + 时间衰减]
    B -->|注入前压缩 LLM提炼/盲截断| C2[压缩后历史]
    R --> M[注入 supervisor 规划 + 子 agent]
    C2 --> M
    Q --> M
    M --> LLM[LLM 生成本轮答复]
```

### 2.3 写入时序与职责对照

一次 run 内，短期原文写入与长期记忆蒸馏在时间上对齐，属于同一 run 的收尾阶段，而非两个独立时机：

- **原文快照**：对话过程中每个图节点执行后由平台自动写入，随执行持续累积；run 结束时磁盘上已存在该轮最终完整快照，而非结束时一次性落盘。
- **长期蒸馏**：run 走到 FINISH 时（`supervisor.py:393`；早停走 `supervisor.py:483`），在返回前额外执行一次 LLM 蒸馏，转 embedding 后写入 `longterm.db`。
- **FINISH 的语义**：标记一次 run（一次用户提交）结束，不代表 thread/session 结束；系统不判定 session 结束。

| 维度 | 短期原文 | 长期记忆 |
|---|---|---|
| 写入时机 | 过程中每个节点执行后持续写 | FINISH 时一次 |
| 执行方 | 平台自动 checkpoint | 代码显式调用 LLM 蒸馏 |
| 记录内容 | 本轮全部对话原话、工具 JSON、答复 | 用户画像、偏好、决策与稳定事实，排除本轮事务 |
| 存储位置 | checkpoint（二进制 pickle / sqlite） | `longterm.db`（向量 BLOB） |
| 用途 | 崩溃续跑、恢复上下文 | 下一轮 / 新会话个性化 |

蒸馏的跳过条件见 1.3：失败步经终局对账决定追加重试时不抽取；蒸馏结果为空时不写库。

---

## 3. 设计要点与边界

1. **原文与要点分离**：原文进 checkpoint，用于崩溃续跑；要点进 md，用于跨步交接。两者都不属于长期记忆。
2. **压缩是消耗品**：`compress.py` 的语义提炼在注入 LLM 时临时生成，用完即弃，不单独落库；原文始终保留在 checkpoint，下次重新压缩。`AGENT_CTX_LLM_COMPRESS` 支持 `off` / `auto`（默认，窗口达 90% 时启用语义提炼）/ `always` 三种模式，LLM 不可达时回落到盲截断。
3. **长期记忆记人不记事务**：`_EXTRACT_PROMPT`（`longterm.py:343-358`）只抽取用户画像、偏好、决策和稳定事实，排除本轮任务数据。
4. **两条链路在 state 层汇合**：长期召回结果写入 `state.recalled_memory`，作为 state 字段随 checkpoint 一并持久化。
5. **降级不中断**：embedding 不可达时召回回落为关键词与标签的词面匹配（`longterm.py:308-315`），不影响主流程；余弦 ≥0.95 的近重复只更新时间戳，不新增记录（`longterm.py:240-248`）。
6. **配置项**：`AGENT_LONGTERM_MEMORY=0` 可整体关闭长期记忆；`AGENT_MEMORY_TOPK`、`AGENT_MEMORY_MIN_SCORE`、`AGENT_MEMORY_RECALL_TYPES` 控制召回数量、相似度门槛和类型过滤。

---

## 4. 数据查看

```bash
# 长期记忆条数与被召回过的条数
python -c "import sqlite3;c=sqlite3.connect('file:memory/longterm.db?mode=ro',uri=True);print(c.execute('select count(*) from memories').fetchone(),c.execute('select count(*) from memories where use_count>0').fetchone())"

# 平台短期原文：pickle.load → msgpack.unpackb → ExtType.data 再 unpackb

# 召回痕迹
grep -h "recalled .*memor" log/*.log | head
```

---

# Memory System (English)

The multi-agent system uses a layered memory architecture with three tiers, separated by scope and lifetime: short-term raw messages, in-run key-point summaries, and long-term memory. The three tiers serve distinct purposes: crash-safe resumption, cross-step context handoff, and cross-session personalization.

- Implementation modules: `longterm.py`, `summary.py`, `compress.py`, `graph.py`, `supervisor.py`, `agents.py`, `state.py`
- Storage locations:
  - Short-term raw messages: `.langgraph_api/*.pckl` (platform mode) or `memory/checkpoints.sqlite` (direct-run mode)
  - In-run key points: `log/<thread>_summary.md`
  - Long-term memory: `memory/longterm.db`

---

## 1. The Three Tiers

### 1.1 Short-term raw messages (within a session, verbatim)

Stores the complete message sequence of a session verbatim — user utterances, raw tool outputs, and agent replies — without distillation.

- **Storage location**
  - `langgraph dev / up`: `.langgraph_api/.langgraph_checkpoint.{1,2,3}.pckl`, keyed as `(thread_id, checkpoint_ns, channel, version) → msgpack(Checkpoint)` (`graph.py:161-169`).
  - Direct `python agent.py`: `memory/checkpoints.sqlite`, written by SqliteSaver (`graph.py:166-170`).
- **When written**: After each graph node executes, a state snapshot is written; snapshots accumulate as the conversation progresses.
- **Content**: HumanMessage user text, ToolMessage raw JSON, and AIMessage intermediate reasoning plus final answers (including `AS_OF` timestamps and numeric conclusions) — all preserved as-is.
- **When read**: On resumption of the same thread, the latest snapshot is loaded by `thread_id` from the persistence layer (`graph.py:183-187`) to restore context and avoid redoing completed steps.

### 1.2 In-run key-point checklist (within a session, distilled)

Condenses the output of completed steps into a checklist that serves as cross-step handoff information for downstream agents.

- **Storage location**: `log/<thread>_summary.md`, also written to the state field `plan_summary` (`state.py:33`).
- **When written**: After each step completes, `_summarize_observations` performs an incremental rolling merge (`summary.py:100-208`); when there is no new output, the existing summary is reused without an LLM call.
- **Content**: What each step accomplished, key numbers, absolute paths of persisted files, and conclusions. Example:
  ```
  - XTX Markets Investigation: Persisted Raw Data: tmp\xtx_careers.html ...
  - Downstream Action: Agents MUST parse these HTML files ... Do not re-crawl these URLs.
  ```
- **When read**: Injected as context when dispatching the next sub-agent (`agents.py:623-627`), informing it of upstream progress and data locations.

### 1.3 Long-term memory (cross-session, vectorized)

Accumulates stable user profile information and preferences for personalization in later sessions.

- **Storage location**: `memory/longterm.db`, a single SQLite table `memories` with columns `type`, `text`, `tags`, `importance`, timestamps, etc.; embeddings are stored as float32 BLOBs and cosine similarity is computed with numpy at recall time (`longterm.py:71-88, 166-178`).
- **When written**: Every time a run reaches FINISH, `extract_and_remember_from_run` is called (`supervisor.py:40-44, 393, 483`), distilling 0-5 memories in a single LLM call. Two trigger points: all steps completed (`supervisor.py:366-393`) or an explicit early stop returned by the re-planning LLM (`supervisor.py:471-483`). FINISH marks the end of one run (one user submission), not the end of a thread/session — the system does not detect session end; each new submission in the same thread via "follow-up chat" is a new run and also triggers distillation. Distillation is skipped when failed steps are adjudicated for retry (`supervisor.py:376-380`), to avoid persisting half-finished work.
- **Content**: Only information that remains valid across sessions is retained, archived under four types: `profile` (user profile), `preference` (preferences), `decision` (decisions and their rationale), and `fact` (stable facts). Task-specific data from the current run (numbers, paths, URLs, timestamps, one-off results) is excluded and left in log/tmp. Examples:
  - `preference`: `User requires strict compliance in financial reports, including labeling undisclosed motives as 'Undisclosed'...`
  - `profile`: `User is interested in US stock market analysis, specifically the Nasdaq 100 index...`
  - `decision`: `When specific institutional data is unavailable, the assistant should clarify data limitations... instead of fabricating names.`
- **When read**: At every graph entry point `run_start`, top-k memories are recalled for the current query (default 5, budget 1600 characters, minimum cosine 0.25; `graph.py:81-105`). The result is written to `state.recalled_memory`, then injected into the supervisor's first planning round (`supervisor.py:542-550`) and into every sub-agent (`agents.py:615-622`).
- **Recall log format**:
  ```
  [longterm] recalled N memory(ies) via vector for query '<user utterance>':
  - (0.72) [preference] The user prefers detailed, structured answers in Chinese...
  ```
  The number in parentheses is the cosine similarity. Recall runs unconditionally at every entry point; there is no pre-check for whether the current question needs memory.

---

## 2. Data Flow

### 2.1 Write path

```mermaid
flowchart LR
    A[User utterance + tool output] -->|after each node| B[(checkpoint raw<br/>.langgraph_api/*.pckl)]
    A -->|after each step| C[Key-point checklist<br/>log/*_summary.md]
    F[FINISH] -->|1 LLM call, 0-5 items| D{Keep cross-session stable items only<br/>profile/preference/decision/fact}
    D -->|embedding v4 dim1024| E[(longterm.db<br/>SQLite + vector BLOB)]
    D -.->|Exclude: run numbers/paths/one-off results| X[stay in log and tmp]
```

### 2.2 Read path (next turn / new session)

```mermaid
flowchart LR
    Q[New user query] --> S[run_start entry]
    S -->|load by thread_id| B[(checkpoint raw)]
    S -->|embed query, recall top-k| E[(longterm.db)]
    E -->|recalled_memory into state| R[score sort + recency decay]
    B -->|pre-injection compression LLM distillation/truncation| C2[compressed history]
    R --> M[Inject into supervisor planning + sub-agents]
    C2 --> M
    Q --> M
    M --> LLM[LLM generates reply]
```

### 2.3 Write Timing and Responsibilities

Within a single run, short-term raw-message writes and long-term distillation are aligned in time as two closing actions of the same run, not two independent moments.

- **Raw snapshots**: Written automatically by the platform after each graph node executes, accumulating as the run progresses. By the time the run ends, the final complete snapshot of that run is already on disk — it is not written all at once at the end.
- **Long-term distillation**: When the run reaches FINISH (`supervisor.py:393`; early stop at `supervisor.py:483`), one LLM distillation is performed before returning, embedded and written to `longterm.db`.
- **Meaning of FINISH**: Marks the end of one run (one user submission), not the end of a thread/session. The system does not detect session end.

| Dimension | Short-term raw messages | Long-term memory |
|---|---|---|
| Write timing | Continuously, after each node executes | Once, at FINISH |
| Performed by | Platform checkpoint (automatic) | Explicit LLM distillation in code |
| Content | All user utterances, tool JSON, and replies of the run | User profile, preferences, decisions, stable facts; excludes run-specific data |
| Storage | Checkpoint (binary pickle / sqlite) | `longterm.db` (vector BLOB) |
| Purpose | Crash-safe resumption, context restoration | Personalization in later turns / sessions |

Conditions that skip distillation are described in 1.3: no extraction when failed steps are adjudicated for retry; no write when distillation yields zero items.

---

## 3. Design Notes and Boundaries

1. **Raw messages and key points are separate**: Raw messages go to the checkpoint for crash-safe resumption; key points go to md for cross-step handoff. Neither is long-term memory.
2. **Compression is disposable**: The semantic distillation in `compress.py` is generated temporarily at injection time, discarded after use, and never persisted separately. The raw messages stay in the checkpoint and are recompressed next time. `AGENT_CTX_LLM_COMPRESS` supports `off`, `auto` (default, enables semantic distillation when the window reaches 90%), and `always`; when the LLM is unavailable, it falls back to blind truncation.
3. **Long-term memory records the person, not the task**: `_EXTRACT_PROMPT` (`longterm.py:343-358`) extracts only user profile, preferences, decisions, and stable facts, excluding task-specific data from the current run.
4. **The two paths converge in state**: Recalled long-term results are written to `state.recalled_memory` and persisted with the checkpoint as a state field.
5. **Graceful degradation**: When embeddings are unavailable, recall falls back to keyword-and-tag lexical matching (`longterm.py:308-315`) without affecting the main flow; near-duplicates (cosine >= 0.95) only update the timestamp and are not inserted again (`longterm.py:240-248`).
6. **Configuration**: `AGENT_LONGTERM_MEMORY=0` disables long-term memory entirely; `AGENT_MEMORY_TOPK`, `AGENT_MEMORY_MIN_SCORE`, and `AGENT_MEMORY_RECALL_TYPES` control the recall count, similarity threshold, and type filtering.
