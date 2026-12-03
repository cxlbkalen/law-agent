# 法律咨询 Agent —— 业务主体逻辑

按**环节（stage）**分目录，一个环节一个顶层包，公共内核单独一层。
每个环节自成闭环：自己的 `README.md`、`data/`、`tests/`，可以单独跑、单独测。

```
logic/
├─ lca_core/           公共内核：配置、模型客户端、全链路 trace（不含任何业务）
├─ user_input/         环节 1｜用户输入：接入 → 归一化 → 内容安全 → 去重        ✅
├─ agent_context/      环节 2｜上下文：滚动摘要 → 组装 → 送模型 → 工具回灌 → 记忆  ✅
├─ retrieval/          环节 3｜检索：接 LAW_RAG 的 hybrid_search                ✅
├─ orchestration/      环节 4｜编排：plan-and-execute 总图 + 对抗辩论分支        ✅
├─ reasoning/          环节 5｜法律推理：要件分析、争点归纳（可并入子任务）      ⏳ 待建
├─ evals/              评测：辩论 golden set（63 条）+ 离线评测脚本
├─ docs/               架构说明、约定
├─ tests/              跨环节契约测试（各环节单测放各自目录里）
├─ .env / .env.example 统一配置（各环节共用）
└─ requirements.txt    依赖（共用）
```

整条链路（`orchestration` 是唯一允许依赖多个环节的地方）：

```
原始输入 → user_input ──► 编排：规划 → 逐任务（按需 retrieval → agent_context）→ 校验 → 汇总
                                                                │
                                              retrieval ────────┘
```

- `EntryPacket.text` → `TurnInput.question`；`RetrievalResult.to_text()` → `TurnInput.rag_text`
- 一层一个门面：`EntryLayer` / `AgentContextLayer` / `Retriever` / `LegalAgent`
- 一轮用户提问只写一条记忆：子任务执行用 `remember=False`，最终答复才落盘
- 一轮对话只有一条 trace、一个 `turn_id`（由 `LegalAgent.run()` 生成并向下透传）
- **地域是检索的全局规则**：用户没明确说地区，一律只查全国性法律，地方法规不进池；
  说了地区才召回对应地方库（详见 [`retrieval/README.md`](retrieval/README.md)）

## 网页聊天入口（推荐）

不用记命令，**双击项目根目录的启动器**：`法律咨询-真实模式.bat`
（DeepSeek + 本地 RAG，会消耗 API 余额；双击后输入 `y` 确认才会启动）。
项目根目录的 `法律咨询-真实模式.bat` 是入口，`logic/开始对话-真实模式.bat`
是同一功能的副本；两者都用 `%~dp0` 定位自身目录，移动整个项目后仍可用。

命令行 `--demo`（假模型 + 假检索）仅保留给开发调试和单元测试使用，
`orchestration/demo.py` 是 345 项离线测试的桩依赖，不对外提供桌面入口。

启动器用 `start /min` 把服务放到后台最小化窗口，然后轮询 `.data/web_url.txt`
拿到实际端口，用 Windows 原生的 `start "" "<url>"` 拉起浏览器，启动器自身退出。
**不用 Python 的 `webbrowser.open()`**——它在部分 Windows 环境会静默失败，
表现就是"只看到一个黑框、没有页面"。bat 文件按 GBK 编码保存，避免 cmd 读
UTF-8 中文出现"不是内部命令"的乱码。

服务只监听 `127.0.0.1`，不会暴露到局域网。用完到任务栏找到最小化的
「法律咨询Agent服务」窗口，关掉它即停止服务（`.data/web_pid.txt` 存了进程号）。
页面会显示模式徽章、费用提示、会话 ID；答复下方直接给出耗时、模型调用次数、
token、检索命中、flags、未完成项，以及可展开的全链路执行轨迹。
连续提问保持同一会话，上下文继续带入；点「开一个新会话」才清空历史。
刷新页面不会丢消息（存在 sessionStorage，关标签页即清）。

命令行等价形式（后端是 FastAPI + uvicorn，需先 `pip install -r requirements.txt`）：

```bash
python web_app.py --demo              # 零成本
python web_app.py                     # 真实模式
python web_app.py --port 9000 --no-browser
```

也可以直接用 uvicorn 加载模块：`python -m uvicorn web_app:app --host 127.0.0.1 --port 8765`；
这种方式会按默认 live 模式预热，适合调试路由。

服务端在后台线程预热，`/api/status` 可查进度；一轮问答在服务端串行处理，
避免并发写同一份 memory 文件。`chat.py` 是早期的控制台入口，保留作备用，
不是默认交互方式。

**会话不会随服务关闭消失**。问答原文落在 `.data/memory/<会话名>/turns.jsonl`，
页面重启后靠这几个接口读写：

| 接口 | 作用 |
|---|---|
| `GET /api/sessions?limit=40` | 会话列表（首问摘要 / 轮数 / 最后更新时间），按最后写入排序 |
| `GET /api/history?session=<key>&limit=20` | 该会话最近 N 轮的问答，用于回放气泡 |
| `POST /api/session/delete` | **永久删除**会话（`shutil.rmtree`，不进回收站） |

前两个只读存档，不碰模型；第三个是全项目**唯一不可逆**的操作，所以路径判断比读接口更严：
解析出来的目录必须正好位于存档根目录下一层（`..`、嵌套路径、根目录本身全部拒绝），
正在回答时直接拒绝（`turns.jsonl` 正在被追加，删到一半会留坏文件），
删完还要调 `MemoryStore.forget_cached()` 清进程内缓存——否则同一进程里模型仍然
"记得"这段已经不存在的对话。
`session` 参数一律先按 `MemoryStore.key` 归一化；归一化后对不上时，只接受
"不含分隔符、父目录就是根目录"的原样名字——这是给手工拷进来的目录留的口子。

左侧栏的「历史会话」就是这些接口的界面：点一条即切换会话（模型也会接着那个
会话的上下文答），行尾的 `×` 永久删除（hover 出现，带一次二次确认）。
会话 id 存在 `localStorage`，气泡缓存存在 `sessionStorage` 且与 session 绑定，
避免换会话时串台。

## 快速开始

```bash
cd logic                      # 或 cd 到你放置本仓库的目录
pip install -r requirements.txt

# 一共 345 项，全离线
python -m unittest user_input.tests.test_ingress              # 36 项
python -m unittest agent_context.tests.test_context           # 26 项
python -m unittest retrieval.tests.test_retrieval             # 22 项
python -m unittest orchestration.tests.test_orchestration     # 30 项
python -m unittest orchestration.tests.test_debate            # 63 项（辩论：触发/契约/幻觉/收敛）
python -m unittest orchestration.tests.test_protocols         # 6 项（层间契约）
python -m unittest orchestration.tests.test_parallel          # 23 项（并发/规则校验/截断）
python -m unittest tests.test_fastpath tests.test_tool_protocol # 15 项（快速路径/工具契约）
python -m unittest tests.test_layout tests.test_llm_client tests.test_trace \
                   tests.test_redact tests.test_retention \
                   tests.test_citation_guard tests.test_latency \
                   tests.test_prefetch tests.test_eval_scoring   # 124 项

# 整条链路（真调模型）
python -m orchestration "公司拖欠工资三个月，能仲裁吗" --trace
# 离线演示：假模型 + 假检索，零成本看清图怎么流转
python -m orchestration --demo --trace "公司拖欠工资三个月，能仲裁吗" --trace-tree
# 离线演示 + 对抗辩论分支（争议焦点分析 / 胜诉概率评估 / 风险提示 才会走）
python -m orchestration --demo --debate "公司拖欠我三个月工资，能认定劳动关系吗"

# 单环节
python -m user_input "公司拖欠工资三个月，能仲裁吗"
python -m retrieval "拖欠工资 仲裁时效"          # 需带 chromadb/BGE 的解释器
python -m agent_context --dry-run "同一句"       # 只看上下文，零成本

# 辩论评测（规则层零成本，CI 可跑；--live 才调模型）
python -m evals.run_debate_eval

# 端到端纯文本评测（真调模型，花钱；--only tx-001 只跑一条）
LCA_OFFLINE=0 python -m evals.run_text_eval --only tx-001,tx-002
# 换一份题集（默认 text_golden.jsonl）
LCA_OFFLINE=0 python -m evals.run_text_eval --golden evals/text_golden_v2.jsonl

# 按当前口径重算历史评测（不调模型，零成本；改了打分逻辑后先跑这个）
python -m evals.run_text_eval --recheck
# 用当前引用护栏重扫历史答复（同样零成本）
python -m evals.run_text_eval --audit
```

> 实测数据见两份报告：
> [`SUMMARY-20261118.md`](evals/reports/SUMMARY-20261118.md)（v1 基线，优化前 + 优化后复测）、
> [`SUMMARY-v2-20261118.md`](evals/reports/SUMMARY-v2-20261118.md)（v2 新题集，优化后 5/6）。
>
> 一句话结论：优化后一道完整问答 39–110 s（看任务数与是否辩论），
> 争议类 3 分半压到 1 分半；快速路径 1 s。
> 争议类问题一轮被出口终检拦下 5–9 处编造条号——变快之后护栏没有变松。
>
> 评测数据本身踩过两个坑，都写在报告里：`fabricated_citations` 曾恒为 0（拿改写后的
> 答案反推"编了几处"），快速路径曾显示 0 token（统计没包 `T.turn()`）。
> **指标恒为 0 最危险的地方不是少报，是它长得像证据。**

**测试全部离线**：测试文件在 import 时设 `LCA_OFFLINE=1`，`ChatClient` 在离线模式下
拒绝创建真实客户端（注入打桩 client 不受影响），所以跑测试不会产生任何 API 费用。
要真实联调时再手动 `LCA_OFFLINE=0 python -m …`。

**检索要用装了依赖的解释器**：本机是 `python`（有 chromadb / torch / jieba）。
默认解释器下检索会返回 `degraded`，链路照跑，只是答复里没有法条依据。

## 各环节文档

| 环节 | 文档 | 入口 |
|---|---|---|
| 用户输入 | [`user_input/README.md`](user_input/README.md) | `python -m user_input` |
| Agent 上下文 | [`agent_context/README.md`](agent_context/README.md) | `python -m agent_context` |
| 检索 | [`retrieval/README.md`](retrieval/README.md) | `python -m retrieval`；查询增强见本环节文档 |
| 编排 | [`orchestration/README.md`](orchestration/README.md) | `python -m orchestration` |
| 公共内核 | [`lca_core/`](lca_core) | `from lca_core import get_settings, ChatClient` |
| 全链路 trace | [`docs/architecture.md`](docs/architecture.md) 第五节 | `python -m lca_core` |
| 对抗辩论 | [`docs/architecture.md`](docs/architecture.md) 第六节 | `python -m orchestration --debate` |
| 辩论评测 | [`evals/`](evals) | `python -m evals.run_debate_eval` |
| 架构与约定 | [`docs/architecture.md`](docs/architecture.md) | — |
| 网页聊天入口 | [`web/index.html`](web/index.html) + [`web_app.py`](web_app.py) | 双击项目根目录 `法律咨询-真实模式.bat` |
| **延迟审计** | [`docs/latency-audit.md`](docs/latency-audit.md) | 慢在哪、省多少、别做什么 |

## 全链路 trace（排障用）

一轮对话 = 一条 trace = 一棵 span 树。四层、每一次模型调用、每一次检索、
每个子任务的每次重试，都挂在同一棵树上，`trace_id` 从入口贯穿到最终答复。

```bash
python -m orchestration "…" --trace-tree      # 跑完直接打印整棵树 + token 汇总
python -m lca_core list --limit 20            # 最近的轮次：耗时/模型次数/token/检索次数
python -m lca_core tree tr_xxxxxxxxxxxx       # 按 id 看某一条的调用树
python -m lca_core stats --days 7             # 平均耗时、平均 token、异常轮次
python -m lca_core clean --days 7             # 清过期 trace（同时修 index）
python -m lca_core prune                      # 只出清单（trace 14 天 / memory 90 天 / sessions 14 天）
python -m lca_core prune --apply              # 确认后才真删，并同步裁 index
```

典型输出（离线演示，3 个任务只有 t2 需要检索，重试到轮数上限）：

```
turn.legal_consult · 37ms
├─ user_input.intake · 6ms · mode=text chars=22 blocked=False dedup=new
├─ orchestration.plan · 1ms · tasks=3 rag_tasks=1
├─ orchestration.task · 1ms · task=t2 needs_rag=True attempt=1 ok=True hits=2
│  ├─ retrieval.search · 3ms · query=<9字> hits=2 engine_ms=3
│  └─ agent_context.context · 2ms · remember=False history=False
│     ├─ agent_context.build · 1ms · window=0 system_hash=a0bc487b rag_chars=248 est_tokens=701
│     └─ memory.archive · 0ms · skipped · skip_reason=子任务不写记忆
├─ orchestration.verify · 1ms · round=3 done=2 missing=1 missing_ids=t2
└─ turn.finish · 0ms · unfinished=1 rounds=3 rag_calls=1
```

默认**不落正文**（`LCA_TRACE_TEXT=0` 只记 `<N字>`），但错误与降级原因照实记 ——
法律场景全是隐私，而排障靠的恰恰是错误信息。落盘在 `.data/traces/<日期>/<trace_id>.jsonl`。
`LCA_TRACE=0` 可整体关闭，`LCA_PRICE_INPUT/LCA_PRICE_OUTPUT` 配了才报成本（不猜单价）。

## 结构化日志（排障用）

JSON Lines 落在 `.data/logs/lca.log`，按大小轮转。每条带
`ts / level / event / trace_id / session_id / turn_id / message`，写盘前统一脱敏。
Web 的 access 记录、启动/完成/失败事件都在这里；失败事件带堆栈，`500` 响应体也会
回传 `trace_id`，可以直接拿去查链路。服务重启后 trace 仍能从磁盘回查。

```bash
python -m lca_core logs --tail 50             # 最近 50 条
python -m lca_core logs tr_xxxxxxxx --tail 20 # 按 trace_id 过滤，日志与链路互查
python -m lca_core logs --level ERROR         # 只看错误
python -m lca_core logs --event turn --json   # 事件名包含匹配，JSON 输出
```

可配：`LCA_LOG_LEVEL`（默认 INFO）、`LCA_LOG_DIR`、`LCA_LOG_MAX_MB`（默认 10）、
`LCA_LOG_CONSOLE=0` 关掉 stderr 输出。日志设施失败永远不打断业务。

## 延迟：快速路径与校验模式

入口图有一条快速路径：寒暄（"你好""在吗"）与澄清（"你是谁"
"你能做什么"）直接在 `orchestration/fastpath.py` 判定并收口，不拆任务、
不检索、不辩论。判定故意保守：文本里出现任何法律线索词就走完整链——
把"你好，我想问下劳动合同"误判成寒暄，比多花 3 秒严重得多。

注意它不是"零模型调用"：入口的内容安全意图判定仍会问一次模型（实测约 1 s / 550 token）。
准确说法是**零业务调用**。旧文档写的"零模型调用 / ¥0"是测量口径遗留的错误——
那次统计没包 `T.turn()`，快速路径没有任务就记成了 0，见 v2 评测报告第一节。

**planner 与 verify 为什么不能合并**：一个在执行前跑、一个在执行后跑，
中间隔着检索与模型调用；合起来等于让模型在没看到结果时判断"是否完成"。
能省的是 verify 的**独立模型调用**，默认 `LCA_VERIFY_MODE=auto`：

- 规则先判（没产出 / 产出过短 / 要法条却零命中 / **答案自己写了"尚未核对"**）→ 未完成
- 判"全部完成"就**零模型调用**直接收口
- 只有判"未完成"才叫模型复核一次，以模型结论为准（误判只多花一次复核，不会错杀）

实测把这一项从 43.8 s / 3300 推理 token 压到 **0 s**。代价是"答了一堆但答非所问"
这类规则看不出的问题会被放过——所以规则里加了"自认未完成"检测，那是产出者
自己写下的最硬证据。要最严就显式设 `model`；要绝对零调用设 `rules`。

**任务并发**：`LCA_TASK_PARALLEL`（默认 3）。互不依赖的任务同时跑，
并发只叠"等模型"的时间；检索始终在主线程过闸串行（Chroma/BGE 不是线程安全的）。
合并顺序固定为派发顺序，与谁先跑完无关；token 预算回到主线程顺序累加。
工作线程用 `copy_context()` 继承上下文，否则 trace 会**静默丢失**——
看着一切正常，span 全没了。

**延迟预算按实测写**：真实链路 81–204 s/轮（见评测报告），所以
`latency_budget_ms` 默认 300 s 是**软目标**（超了只打 `latency_over` 标记）。
早期把它设成 15 s 的后果不是"快"，而是辩论分支永远被判超预算、从未真正运行。
要压到 60 s 内，得砍调用次数（`verify_mode=rules`、合并规划），不是调小这个数。

**单场景直答**（`solo_route`，默认开）：一个问题只含一个争议场景时，跳过
"规划 → 多任务 → 汇总"三段串行生成，直接 **一次检索 + 一次生成** 出答复。

判在 `fastpath.detect_solo()`，规则保守：出现并列（分别/以及/、/；）、比较
（区别/优先/哪个）、时间（当时/旧法）、指代（这两个）、评断（胜诉/能赢）、
或"法名+条号"，一律交回完整链。误判的代价是**漏答一个真问题**，比多花 40 秒严重。

实测「自行车追尾电动车怎么办」：

| 口径 | 完整链 | 单场景直答 |
|---|---|---|
| 耗时 | 62 s | **20 s**（其中检索 9.3 s 是首次冷启动） |
| 模型调用 | 7 次（规划 1 + 子任务 4 + 汇总 1 + 复核 1） | **1 次** |
| token | 27,545 | **3,087** |
| 检索 | 2 次 / 10 条 | 1 次 / 5 条 |
| 任务 | 4/4 | 1/1 |

失败即回落：模型空产出或检索能力不可用（`retriever.available=False`）时返回
`solo_fallback`，图自动退回完整链，绝不让"少调几次模型"变成"答不出来"。
`LCA_SOLO_ROUTE=0` 可关掉做 A/B。

**子任务输出预算**：`LCA_TASK_MAX_TOKENS`（默认 1800）。子任务只要要点式结论，
过去跟最终答复共用 6144，等于每次都允许它写一篇长文——4 个子任务能吃掉整轮
27.5k token 的一大半。注意推理 token 也占这条预算，压到 1200 以下会出现
"只剩思考、正文为空"，1800 是与 planner 同档的安全值。

**流式输出**：`lca_core/llm.py` 解析 OpenAI 兼容 SSE 的 `choices[].delta.content`，
逐段回调 `stream_sink`；服务端 `GET /api/stream` 转发 `status/delta/done/failed`，
前端 EventSource 逐字显示。只用于最终答复与快路径，规划/子任务/校验仍非流式。

流式与出口终检的冲突用**两段式**解决：流式内容只作预览，`done` 事件携带的是
**终检之后的定稿**（`sanitize_answer_citations` 改过的条号已替换），前端收到
`done` 就把预览气泡整条替换掉。所以用户不会看到"先给一个编造条号、再偷偷改掉"。

## 对抗辩论（只在争议类问题上开）

三个 Agent、五个步骤、一轮封顶，**不是所有问题都开**——全开只会让每个回答都慢一倍：

```
plan ─► … ─► verify ─[准备收口]─► debate ─► finalize
                                   ├─ advocate   正方：只构建论证
                                   ├─ challenge  反方：只攻击，不做结论
                                   ├─ adjudicate 裁判：只画争议地图（不给胜诉率）
                                   ├─ verify_citations  机械闸门：三道 + 出口终检
                                   └─ converge   代码收敛：合并/降档/降级
```

**触发条件（全部满足）**：任务类型 ∈ {争议焦点分析, 胜诉概率评估, 风险提示}、
检索未降级、命中 ≥2 条、剩余 token ≥6000、剩余时间 ≥4000ms。
任何一条不满足就返回 `None`，主流程完全不受影响。不辩的原因写进 `flags`
（`disabled / task_type_not_whitelisted / rag_degraded / few_hits / budget_exceeded / latency_exhausted`）。

**三个角色各只做一件事**，这是防"越权"的关键：正方不自评胜算，反方只攻击不给结论，
裁判**数据结构里就没有胜诉率字段**——它想给也给不出来。

**三道引用闸夹在 Agent 之间**（不是最后扫一遍）：正方输出后丢无据论点 →
反方只看到洗过的论点；反方输出后按严重度分流（致命/重大无据**整条丢**，
轻微保留但标 `verified=False`）→ 裁判只看可核的攻击；裁判输出后剔除无据争议点。
最后还有出口终检：答复里的「《法规》第N条」必须能映射回本轮命中，映射不上就把条号换成
自然中文短语「一般性法律规则」（**只换引用，不删句子**；绝不向用户吐方括号占位符），
并在答案末尾统一追加一句核实提示（说明条号未精确核对、建议咨询执业律师）。
旧版用 28 字长占位符，实测插在句中直接把"召回…至第三十八条"切成病句，才改成现在的写法。
校验是**条号级**的，不是只看法名：同一部法检出第 38 条，不等于答案里写第 87 条也有出处；
命中「第三十六条至第三十八条」这种区间时，区间内的条号算可核、区间外不算。
这里踩过一个真坑：旧版用 `cn_number()` 直接解析 Hit 的「第三十八条」，
带「第/条」解析失败返回 None，导致条号判断恒真——**法名对就放行**。
修法见 `article_span()`，回归测试在 `tests/test_citation_guard.py`。
  `synthesize.md` 第 8、9 条是对应的提示词硬约束：无依据时不得写任何"法规名+条号"，
  答复开头必须声明未检索到、建议咨询律师。

**裁决交给代码**，置信度可复算：起点是裁判自报档位，出现致命争点降一档、
丢弃攻击超阈值降一档、有效论点 <2 降一档，到「低」为止。
反 sycophancy 三条：不把正方自评传给反方、反方温度 0.1 < 正方 0.3、可换模型。

**评测门槛**：`evals/debate_golden.jsonl` 63 条（33 条应触发 + 6 类不触发原因各若干）。
规则层必须 100% 通过才算这个分支成立——它已经写进 `test_debate.py`，改坏了会先红。

## 数据留存与脱敏

法律场景的会话原文全是隐私，所以落盘这一层做两件事：

- **遮蔽强标识**（`lca_core/redact.py`）：身份证、手机号、银行卡、邮箱、车牌 →
  `138****5678` / `（2024）京0105民初****号` / `北京市朝阳区建国路〔详细门牌已隐去〕`。
  **金额、日期、姓名、省市与区县保留**——"欠了 8000 元、2024-01-05 离职"
  正是记忆存在的理由；管辖判断靠省市县，能定位到具体那一户的门牌才遮。
  正则认不出的描述（"朝阳区那套两居室"）可注入 NER：`set_ner_hook(fn)`，
  不引入 NLP 依赖。
  内存里是原文（当轮分析要用），只有写盘（`.data/memory`、`.data/traces`）时脱敏。
- **按天轮转**（`lca_core/retention.py`）：trace 默认留 14 天、memory 留 90 天，
  超量按最旧优先删；`prune` 默认只出清单，`--apply` 才动文件，
  删文件同时裁 `index.jsonl`（否则查到的记录点进去是空的）。
  今天的 trace 与今天活跃的会话**永不删除**。

## 六条硬约定

1. **层间只走数据结构**。每层对外只有 `types.py` + 一个门面类，别的环节不 import 它的内部函数。
   依赖方向是 DAG：`user_input / retrieval / agent_context → lca_core`，
   只有 `orchestration` 能同时依赖前三者（它就是把它们接起来的那层）。
2. **公共能力下沉到 `lca_core`**。第二次用到同一段代码时再下沉，不预建空目录。
3. **词表/提示词等易变资产放各环节的 `data/`**，不写在 `.py` 里（改文案不该碰逻辑）。
4. **埋点绝不打断业务**。`span()/event()` 在没有 trace 时是空操作，记录与落盘全吞异常：
   宁可丢一条 trace，不能丢一次答复。
5. **裁决交给代码，不交给模型**。该不该辩、引用可不可核、置信度几档、降级到哪一步，
   全是可复算的纯函数（`debate/trigger.py`、`citations.py`、`converge.py`）。
   模型的产出只当输入，不当结论——同一条 trace 重放，档位必须一样。
6. **降级不抛异常**。任何环节失败都退回一个"更弱但可用"的结果：
   检索炸了变 `degraded`、辩论失败变 `None`、模型不可用走兜底文案。
   主流程永远拿到可回给用户的东西，失败原因写进 `flags` 与 trace。

拒答有两种原因，共用一个出口，但要能分得开：

| 原因 | 回答的问题 | 判定位置 | 话术 | 标记 |
|---|---|---|---|---|
| 内容违规 | 这句话能不能说 | 逐句意图判定 | `REPLY_BLOCK` | `level=model` |
| 与法律无关 | 这句话该不该我答 | 同一次判定的 `off_topic` 类别 | `reply_off_topic()` | `off_topic:类别` |

判定只花一次模型调用——"是不是法律问题"是逐句意图判定的第六个类别，与安全判定
共享同一批句子、同一份 JSON。下游只看 `EntryPacket.blocked` 一个布尔，
但要说得清"为什么拒"就得靠 `off_topic` 这个标记：违规是"我不能协助"，
领域不符是"我只处理法律问题"，两句话不能混着说。

## 环境与模型

`.env` 已在 `logic/` 下配好，与项目根目录 `../.env` 一致：**DeepSeek**，
`MODEL_NAME=deepseek-flash`。所有命令都在 `logic/` 下执行，各环节用相对仓库根的绝对包名互相引用。

`deepseek-flash` 是**思考型**模型（先 `reasoning_content` 再 `content`），实测有三条必须注意：

1. **推理 token 占用 `max_tokens`**。给小了会只剩推理、正文为空 —— 所以默认 `LLM_MAX_TOKENS=4096`，
   客户端发现 `finish_reason=length` 且正文为空时会自动翻倍重试一次；
2. **`reasoning_content` 不回传**。回传既贵（一轮几百 token）又违反官方建议，
   `lca_core` 在发请求前统一清洗消息，只保留 `role/content/tool_calls/tool_call_id/name`；
3. **不支持 `tool_choice=required`**（思考模式直接 400），客户端自动退回 `auto`。

**视觉端点要另配**：DeepSeek 没有视觉能力，`VISION_MODEL` 指向 qwen-vl / glm-4v 之类即可，
不配时图片走"待重试"降级。
