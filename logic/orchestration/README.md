# 环节 5｜编排（orchestration）：plan-and-execute

把前面几层接成一条能跑通的链路：**模型先拆子任务，再逐个完成，最后校验；没完成的如实说出来。**

```
用户输入
   │
   ▼
 intake ──被内容安全拦下──► reject ─────────────────────► END
   │   （user_input：归一化 + 审核 + 去重）
   ▼
 plan        （模型出子任务 JSON：目标 / 是否需要检索 / 完成标准 / 依赖）
   │
   ▼
 dispatch ◄────────────────────────────────┐
   │ 有可跑任务（依赖已满足）                  │
   ▼                                         │
 execute      （该任务需要检索才检索 → 调模型） │
   │                                         │
   └────────► dispatch                       │
                 │ 队列空                      │
                 ▼                            │
              verify ──未完成且轮数<3──► revise
                 │
                 └─全完成 / 轮数用尽──► finalize ──► END
```

## 入口的五条路（`graph.after_intake` 决定）

不是所有问题都值得走上面那张图。入口按"问题形状"分流，判定全在
`fastpath.py`，纯规则、零模型调用：

| 路径 | 触发条件 | 模型调用 | 实测 |
|---|---|---|---|
| `reject` | 输入层已经拒了：内容安全拦截，或与法律无关 | 0 | 入口即收口 |
| `fast` | 寒暄 / "你能做什么" | 0 次业务调用 | 1 s |
| `strong` | 问题里有「法名 + 条号」 | 1 次 | 宪法第五条 5.1 s / 1,073 token |
| `solo` | **单场景咨询**：无并列/比较/时间/指代/评断，且不含条号 | 1 次 | 自行车追尾 20 s / 3.1k token |
| `plan` | 其余（多子问、比较、时间穿越、要评断） | ≥ 3 次 | 复合问题 25 s 起 |

`reject` 排在四条路之前判：输入层的 `EntryPacket.blocked` 一旦为真，规划、检索、
生成全部不发生。拒答话术由输入层给出（`packet.refusal`），这里只负责把
`off_topic:<类别>` 记进 flags——两种拒答的话术与口径不同，混成一个布尔值就查不清原因。

判定一律**保守**：任何一条不确定就交回完整链。误判的代价是漏答一个真问题，
比多花 40 秒严重得多。`LCA_SOLO_ROUTE=0` 可关掉单场景直答做 A/B。

两条旁路（`strong` / `solo`）都实现成"失败即回落"：拿不到命中或模型空产出时
返回 `*_fallback`，图自动接回 `plan`，绝不让"省几次调用"变成"答不出来"。

## 咨询类型：科普 vs 案件（`consult_mode.py`）

同一套模板套两种问题，两头不讨好：

```
用户：杀人犯法吗
系统：……仅凭这句话还无法判断。## 需要你补充：事发时间、地点、双方关系、伤情程度、
      是否报警、是否鉴定、对方身份、你希望达到什么结果……
```

用户只想确认一条规则，系统却要他填一张案情表；反过来真的遇到事的人，最需要的
恰恰是那串清单。所以入口先分一次流（纯规则、零模型调用）：

| 信号 | 分值 |
|---|---|
| 第一人称（我 / 我们 / 咱） | +2 |
| 具体他人（对方 / 房东 / 老板 / 商家 / 邻居…） | +2 |
| 具体时间（昨天 / 上周 / 上个月…） | +2 |
| 具体金额（3000 元 / 5 万） | +2 |
| 已发生（被X / X了 / 已经 / 后来）且与上面同现 | +2 |
| 第一人称 + 我的事（离婚/辞退/欠/撞/住院…） | +2 |
| 纯规则问法（犯法吗 / 判几年 / 什么罪 / 区别 / 要件） | −3 |

≥3 判 `case`，否则 `knowledge`。**默认科普**，因为两种误判的代价不对称：
判成科普最多少问一句（规则和依据照样给全），判成案件却会让用户对着一张表发懵。

判完之后，三条链路都改口径：

| 位置 | 科普 | 案件 |
|---|---|---|
| 规划（`plan_*.md`） | 不许安排 `clarify` 任务 | 允许且鼓励一个 `clarify` |
| 规划兜底（代码） | 模型硬给也会被 `drop_clarify` 拿掉 | 保留 |
| 汇总（`answer_*.md`） | 结论 → 依据 → 边界；**不要**「需要你补充」 | 先给能确定的判断，紧接着追问 3–5 个问题 |
| 单场景直答（`_solo_block`） | 同上，一次成稿 | 同上 |

提示词放在 `data/prompts/`，改文案不用碰逻辑；分流判定放在代码里，因为它必须可单测、
可复现——同一个问题重放十次，结论必须一样。

实测（真实 DeepSeek）：

```
杀人犯法吗
  consult:knowledge  42.1s  9,063 token  974 字
  含「需要你补充」: False   含「无法判断」: False
  结构：结论 → 法律依据（含条文原文）→ 后果对照表 → 三点说明

我朋友昨天在酒吧被人打了，现在住院，对方想私了
  consult:case  plan=[analysis, analysis, clarify]  73.3s  9,445 token  1,344 字
  结构：先回核心问题（2 段能确定的定性）→ **紧接着「先问清楚这几件事」5 问** → 法律依据
```

## 文件与职责

| 文件 | 负责 |
|---|---|
| `types.py` | `Task` / `TaskResult` / `VerifyReport` / `FlowStats` / `FlowOutput` |
| `prompts.py` | 提示词读取（`data/prompts/*.md`，按 mtime 热更新） |
| `planner.py` | `plan()` 出任务、`verify()` 判完成度；两个都是"结构化模型调用 + 强容错" |
| `consult_mode.py` | 科普 / 案件分流（纯规则，可单测） |
| `nodes.py` | 8 个节点 + `AgentState`（state 定义在 `nodes.py` 里，和节点放一起） |
| `graph.py` | `StateGraph` 装配 + `LegalAgent` 门面 |
| `demo.py` | 离线演示：脚本化假模型 + 假检索，`--demo` 用 |
| `protocols.py` | 层间契约：`LLMLike` / `RetrieverLike` / `ContextLike` / `EntryLike` |
| `cli.py` | `python -m orchestration` |
| `debate/` | 对抗辩论子图（见下） |

`debate/` 内部再切一层：`types.py`（纯数据契约）、`trigger.py`（要不要辩）、
`citations.py`（三道引用闸 + 出口终检）、`converge.py`（合并/降档/降级）四个纯函数模块，
加 `roles.py`（唯一 import `lca_core.llm` 的地方）与 `graph.py`（五步线性执行）。
`__init__.py` **故意不 import roles/graph**——否则一个纯数据契约会拉起整条模型调用链。

## State：图上流动的唯一真相

```python
class AgentState(TypedDict, total=False):
    # 输入
    request, session_id, turn_id, trace_id, t0   # turn_id/trace_id 由 run() 统一生成
    # 输入层产物
    packet, question, blocked
    # 计划
    plan: list[Task]
    # 执行
    current: str            # dispatch 决定这一圈跑谁
    results: list[TaskResult]
    rag_results: list[RetrievalResult]   # 每个任务的检索结果，最后跨任务去重合并
    # 校验
    rounds: int
    verify: VerifyReport
    # 出口
    answer, stats, flags, errors, trace, output
```

节点一律**返回新列表**（`dataclasses.replace` 改字段），不改老对象。
理由很实际：LangGraph 会把 state 快照下来，原地改对象会让"第 1 轮"和"第 3 轮"
看到同一份数据，排查时完全对不上账。

## 节点各自只做一件事

| 节点 | 做什么 | 不做什么 |
|---|---|---|
| `intake` | 过用户输入层；被拦就置 `blocked` 并给出话术 | 不做规划（被拦的内容不该进模型） |
| `plan` | 调模型拆任务；失败退化为单任务 | 不执行、不检索 |
| `dispatch` | 挑**一个**依赖已满足的 pending 任务；依赖失败的标 `skipped` | 不执行；不判断完成度 |
| `execute` | 按 `needs_rag` 决定是否检索 → 组任务提示词 → 调模型 | 不写长期记忆（`remember=False`） |
| `verify` | 调模型逐条判完成度；轮数 +1 | 不修内容，只给结论与改进提示 |
| `revise` | 把未完成项重置为待执行，带上校验意见 | 不重新规划（重试 ≠ 重规划） |
| `finalize` | 跨任务合并法条 → 交给上下文层生成最终答复（这轮才写记忆） | 不新增法条 |
| `reject` | 被拦时的出口 | — |

## 三条关键设计

**1. 一次只跑一个任务（dispatch → execute → dispatch）。**
不是"批量跑完再看"，而是每跑完一个就回到调度。
好处：依赖关系天然可用（前一个完成后，后一个在同一轮就能被挑中）；
失败的任务可以立刻影响下游（依赖它的直接跳过，不用白跑一遍）。

**2. `needs_rag` 是任务的属性，不是流程的默认动作。**
「梳理时间线」「列材料清单」「说明办事流程」这些任务不该检索。
硬跑一遍除了慢，还会把无关法条灌进上下文——模型看见法条就想引用，
反而把答复写偏。`--demo` 里三个任务只有一个真的触发检索，可以直观看到。

**3. 重试有上限，且上限到了必须如实说。**
`rounds` 就是校验次数，默认 3（`LCA_PLAN_MAX_ROUNDS`）。
用尽后 `finalize` 照常出答复，但：
- `FlowOutput.unfinished` 列出没做完的任务（`status != done`）；
- 汇总提示里对每一项都标了「已完成 / 跳过 / 未完成」，并明确要求模型**不许写成已完成**；
- `flags` 里带 `unfinished:N`，方便监控。

## 容错：每一处失败都退化成"还能出结果"

| 故障 | 退化行为 | 标记 |
|---|---|---|
| 规划调用失败 / JSON 不通 | 退化成"一个问题一个任务" | `plan_fallback:*` |
| 校验调用失败 | 按"接受"处理，不再循环 | `verify_degraded` |
| 检索不可用 | 任务照跑，答复里如实说没有法条依据 | `rag_degraded` |
| 单任务调用失败 | 该任务标 `failed`，依赖它的任务标 `skipped` | `task_error` |
| 汇总调用失败 | 输出"已完成/未完成"清单，不给法律结论 | `final_fallback` |

最后一条尤其重要：模型全挂的时候，**宁可只报进度，也不要生成没有依据的法律结论**。

## 用法

```bash
# 整条链路（会真调模型）
python -m orchestration "公司拖欠我三个月工资，能仲裁吗" --trace

# 离线演示：假模型 + 假检索，零成本看清图的流转
python -m orchestration --demo --trace "公司拖欠工资能仲裁吗"

# 跑完直接打印整棵 trace 树（每步耗时、token、哪个任务重试了几轮）
python -m orchestration --demo "公司拖欠工资能仲裁吗" --trace-tree

# 只看怎么拆任务，不执行
python -m orchestration --plan-only "公司拖欠工资能仲裁吗"

# 依赖状态
python -m orchestration --stats

# 对抗辩论：争议焦点/胜诉概率/风险提示 三类问题才会真的开辩
python -m orchestration --demo --debate "公司拖欠我三个月工资，能认定劳动关系吗"
python -m orchestration "…" --no-debate        # 强制关掉，对比两种输出
```

```python
from orchestration import LegalAgent

agent = LegalAgent()
out = agent.run("公司拖欠我三个月工资，能仲裁吗", session_id="u1")
print(out.answer)
print(out.stats.brief())                       # 任务 2/3 完成｜3 轮校验｜检索 1 次…
print([t.goal for t in out.unfinished])        # 没做完的，如实在这里
print(out.trace_id)                            # 拿它去 python -m lca_core tree <id> 看全链路
```

## 配置

| 变量 | 默认 | 含义 |
|---|---|---|
| `LCA_PLAN_MAX_ROUNDS` | `3` | 校验/重试轮数上限 |
| `LCA_PLAN_MAX_TASKS` | `5` | 单轮最多拆几个子任务 |
| `LCA_PLAN_PROMPT_DIR` | 本层 `data/prompts` | 提示词目录 |
| `LCA_RAG_*` | 见 `retrieval/README.md` | 检索参数 |
| `LCA_DEBATE` | `1` | 辩论总开关 |
| `LCA_TOKEN_BUDGET` | `40000` | 单轮 token 预算（不够就不辩） |
| `LCA_LATENCY_BUDGET_MS` | `15000` | 单轮延迟预算（不够就不重试、不辩） |
| `LCA_PREFETCH_RAG` | `1` | 规划后一次性预取检索 |
| 其余辩论项 | 见 `.env.example` | 白名单、阈值、三个温度、越界词 |

## 已知边界

- **重试不重规划**：同一批任务重跑，只是把校验意见带进提示词。若问题本身就拆错了，
  三轮都会错——这时应该重新规划，后续再补。
- **执行不并发，只预取并发**：子任务串行（有依赖、要写同一份上下文、预算要算准）；
  检索在规划后一次性预取，`Retriever.concurrent` 为真的引擎（远程）才并打，
  本地 BM25 + 向量并发只会更慢。
- **辩论只辩一轮**：正方一次、反方一次、裁判一次，没有多轮互辩。多轮的成本是线性涨的，
  而 v1 想先验证"多视角是否真的提升质量"，盲辩（反方看不到正方论点）留作 v2 的 A/B。
- **辩论分支的存在以 golden set 为前提**：`evals/run_debate_eval.py` 规则层不达标就不该保留。
- **校验器与执行者是同一个模型**，存在"自己判自己"的偏差；生产上建议换成独立模型或规则校验。
- 子任务之间只传结论摘要（各 360/700 字），不做全量上下文透传——省 token，也可能丢细节。
