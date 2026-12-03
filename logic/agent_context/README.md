# 环节 2｜Agent 上下文（agent_context）

负责"模型这一轮到底看见什么"。输入一句话 + 本轮召回文本，输出答复 + 完整的上下文账本。

```
TurnInput(question, rag_text, session_id)
   │
   ├─ 1. 压缩：最近 5 轮**完整**保留（问答+工具调用+工具返回），更早的压成分段摘要
   ├─ 2. 组装：[system+摘要] + [最近 5 轮完整对话] + [本轮提问 + 本轮 RAG 原文]
   ├─ 3. 送模型（可带工具）
   ├─ 4. 有 tool_calls → 执行 → 结果以 role=tool 拼回本轮 → 再送模型（最多 3 轮）
   └─ 5. 存档：本轮问答、RAG 原文、工具记录写进长期记忆 + 关系库 → TurnOutput
```

## 一条铁律：系统提示词绝不丢失

`messages[0]` 永远是 `data/prompts/system.md` 的**逐字原文**，压缩只能动历史。
摘要不是另起一条 `system` 消息（不少端点只认第一条 system，第二条会被忽略甚至 400），
而是拼在系统提示词正文之后：

```
你是一个法律咨询辅助Agent……（system.md 原文，一字不改）

# 会话历史摘要（早于最近若干轮的对话，已压缩）
- 2024-03 入职甲公司，月薪 8000 元
- …
```

每次组装都会算 `system_hash`（sha256 前 16 位）写进统计与存档：事后能核对
"那一轮用的是哪版提示词"，改完提示词也能立刻看出上下文是否换了版本。

## 最近 5 轮是"完整"的

回放的不只是问答，而是这一轮真实发生过的整段消息序列：

```
user       公司欠薪三个月，能仲裁吗          ← 只留用户那句话，不带当轮召回原文
assistant  [tool_calls] lookup_law(kw=时效)   ← 当时调了什么工具、参数是什么
tool       查到：《劳动争议调解仲裁法》第二十七条…… ← 工具返回（按 replay_tool_chars 裁剪）
assistant  可以，仲裁时效为一年……            ← 最终答复
```

上一轮查过哪部法、拿到什么条文，是模型这一轮继续判断的依据；只回放问答的话，
它会重复检索，或者把已经确认的事实忘掉。**当轮的召回原文不回放**——它已经写进
答复里了，重放一遍只会让五轮窗口迅速爆掉（单轮召回上限 8000 字）。

结构合法性由 `_repair()` 兜住：找不到归属的 `role=tool` 丢弃（否则端点 400），
声明过却没结果的调用补一条占位（中途崩过、被截断过的历史都能安全回放）。

## 分段摘要与关系库

摘要不是"一路合并成一段"，而是每次压缩**新增一段**，每段有自己的 `summary_id`：

```
summaries                          summary_turns（关联表）
sm_e69a7fcbc1  第1-2轮  "…"   ←→   sm_e69a7fcbc1 ↔ t_2b29e0f8 / t_372ec3fc
sm_92e3ef12eb  第3-4轮  "…"   ←→   sm_92e3ef12eb ↔ t_fc2d0526 / t_cdf169ac
```

- 段数攒到总字数超过 `LCA_CTX_SUMMARY_CHARS` 时，把**旧段**合并一次
  （最近一段保持原样，细节最要紧），旧段只打 `superseded_by` 不删关联行；
- 原文落在 `turns` 表（SQLite，`<root>/index.db`），顺着 `summary_id` 就能把
  那几轮的原文取回来：`store.summary_turn_ids(summary_id)`，反向也能查
  "这句话被哪几段摘要引用过"：`db.summaries_of_turn(turn_id)`；
- 老会话第一次被读到时自动升级：`summary.json`（无 id 的整段摘要）搬成一段带 id
  的摘要，纯 `turns.jsonl` 存档自动回填进关系库，不需要手工迁移。

| 决策 | 原因 |
|---|---|
| 按"出窗即压"，不按长度阈值 | 阈值判定要估 token，估错了要么白压要么爆窗；按轮数压规则确定、可测 |
| 每段独立、只压一次 | 每轮重写整段摘要，事实会一轮一轮掉，而且越到后面越慢 |
| 记录 `to_index` + 段 id | 避免同一批轮次被反复送摘要，也让"这段摘要是哪几轮"可查 |
| 摘要失败降级为本地拼摘要 | 宁可摘要糙，也不能因为摘要模型挂了卡死整轮对话，打 `summary_fallback` 标记 |
| 原文全量双写 `turns.jsonl` + SQLite | 文件是最后一道保险（追加即写、断电只毁一行、cat 就能核对），库负责关联查询 |
| 最近 5 轮回放**完整**轮次 | 工具往返是下一轮判断的依据，删掉它模型会重复检索、前后矛盾 |

摘要保留优先级（`data/prompts/summary.md` / `summary_segment.md`）：当事人关系 →
时间线 → 金额/证据 → 已明确诉求 → 已有结论与法条名 → 未解决问题。
分段模板额外要求"只写这一段新出现的、别重复前文摘要"，避免同一件事在窗口里出现两遍。

## 工具回灌

`tools.py` 不关心工具背后是 MCP 还是本地函数，只做三件事：给模型看 schema、
按 `name + JSON 参数` 执行、把结果压成一段文本。对 MCP 用鸭子类型探测
（`specs` / `tools` / `to_function_schema` / `call_text`），装不上 `mcpkit` 也不会整层起不来。

```python
from agent_context import AgentContextLayer, ToolBox

layer = AgentContextLayer(toolbox=ToolBox(atom))        # atom 是 MCPAtom
layer.run(TurnInput(question="…", rag_text="…", session_id="u1"))
```

失败也是"成功返回一条文本"：模型看到 `[工具执行失败] …` 才知道要换路子，
错误被吞掉反而会让它继续瞎猜。工具轮数用尽时插入一条系统提示，逼它用手上信息收口。

## 目录

```
agent_context/
├─ types.py       TurnInput / ToolCallRecord / TurnRecord / ContextStats / TurnOutput
├─ memory.py      长期记忆：turns.jsonl 原文 + 关系库读写 + 永久删除
├─ relations.py   关系库（SQLite）：turns / summaries / summary_turns 三张表
├─ context.py     组装 + 完整轮次回放 + 分段摘要（系统提示词钉首位）
├─ tools.py       MCP / 本地函数 → OpenAI tools → 执行 → 拼回上下文
├─ nodes.py       LangGraph 节点（prepare / llm / tools / wrap_up / finalize）
├─ graph.py       图装配 + AgentContextLayer 门面
├─ cli.py         python -m agent_context
├─ data/prompts/  system.md（逐字不改）、summary.md、summary_segment.md
└─ tests/         51 项，不联网（模型全部脚本化）
```

## 用法

```python
from agent_context import AgentContextLayer, TurnInput

layer = AgentContextLayer()
out = layer.run(TurnInput(
    question="公司拖欠工资三个月，能仲裁吗",       # 来自用户输入层的 EntryPacket.text
    rag_text="《劳动争议调解仲裁法》第二十七条……",  # 来自检索层拼好的召回纯文本
    session_id="u1",
))
print(out.answer)
print(out.stats.brief())      # 轮次 5/9（摘要 4）｜2729字≈1364tok｜工具 2 次
print(out.flags)              # 降级/截断/工具异常等标记
```

```bash
python -m agent_context --dry-run --session s1 "同一句"   # 只看上下文，不调模型
python -m agent_context --stats --session s1              # 记忆、工具、配置快照
python -m agent_context --summary --session s1            # 当前滚动摘要
python -m agent_context "问题" --messages --trace          # 全过程可视化
```

## 配置（`.env`）

| 变量 | 默认 | 含义 |
|---|---|---|
| `LCA_MEMORY_DIR` | `.data/memory` | 长期记忆根目录（关系库 `index.db` 也在这里） |
| `LCA_CTX_KEEP` | `5` | 最近 N 轮完整保留（含工具往返） |
| `LCA_CTX_SUMMARY_CHARS` | `1200` | 分段摘要注入的总预算，超了合并旧段 |
| `LCA_CTX_SUMMARY_SEGMENT_CHARS` | `500` | 单段摘要的目标长度 |
| `LCA_CTX_MAX_RAG` | `0` | 单轮 RAG 正文上限，0=不截断 |
| `LCA_CTX_TOOL_ROUNDS` | `3` | 单轮最多几轮工具调用 |
| `LCA_CTX_TOOL_RESULT_CHARS` | `6000` | 单条工具返回回灌上限 |
| `LCA_CTX_REPLAY_TOOL_CHARS` | `1200` | 回放历史时单条工具结果的裁剪上限 |

模型侧由 `lca_core` 统一处理（`deepseek-flash` 是思考型）：推理 token 计入 `max_tokens`，
摘要调用的输出预算按 `max(1024, 摘要字数)` 给，不会出现"推理吃完预算、摘要为空"。
真实用量记在 `TurnRecord.usage`（`prompt_tokens / completion_tokens / total_tokens`），
`stats.est_tokens` 只是按 1.6 字符/token 的粗略估算。

## 验收标准

1. `messages[0]` 恒为 system，内容以 `system.md` 原文开头，会话再长也不变；
2. 会话超过 5 轮时，窗口恒为 5 轮且**每轮完整**（问答 + 工具调用 + 工具返回），
   更早的进分段摘要，`turns.jsonl` 与关系库里的原文一条不少；
3. 最后一条 user 消息同时含本轮提问与本轮 RAG 原文；未召回到时明确写出"未命中"，
   防止模型凭印象编法条；
4. 每段摘要都有自己的 `summary_id`，且能通过关联表反查到它覆盖的原文 `turn_id`；
5. 永久删除会话时，目录、关系库里的原文与摘要、进程内缓存三样同时消失，
   下一次 `load_turns` 不会把它读回来。
