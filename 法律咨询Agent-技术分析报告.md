# 法律咨询 Agent —— 全面技术分析报告

> 分析对象：`D:\LCA` 全项目（LAW_RAG 检索系统 + logic 业务逻辑 + MCP 工具层 + 数据与后端基础设施）
> 分析日期：2026-11-22
> 说明：本文数字均来自实际源码、数据库只读查询与项目文档；引用格式为 `文件:行号` 或 `类名/函数名`。标注"作者实测"的数据引自项目内复盘/评测报告，本次未复跑模型。

---

## 目录

1. [系统总览](#1-系统总览)
2. [RAG 检索系统：关系库、向量库与检索全链路](#2-rag-检索系统关系库向量库与检索全链路)
3. [Agent 体系：用户输入层、记忆与上下文、范式与组件](#3-agent-体系用户输入层记忆与上下文范式与组件)
4. [后端基础设施：追踪、日志、FastAPI](#4-后端基础设施追踪日志fastapi)
5. [MCP 工具层与数据资产](#5-mcp-工具层与数据资产)
6. [横切设计哲学与工程经验](#6-横切设计哲学与工程经验)
7. [附录：关键参数与数字速查](#7-附录关键参数与数字速查)

---

## 1. 系统总览

### 1.1 它是什么

一个面向中国现行法律法规的**本地法律咨询 Agent**：用户用自然语言提问，系统经内容安全与领域判定后，按需检索本地法规库（29,318 部法规 / 45.2 万切片），再由大模型规划子任务、逐项检索与推理、校验汇总，最终给出带条号引用与免责声明的答复。争议类问题还会触发三 Agent 对抗辩论。整套系统以桌面 bat 双击启动、监听 `127.0.0.1` 的 FastAPI 网页形式交付，全程本地、数据不出机。

### 1.2 四大子系统与依赖方向

```
D:\LCA
├─ LAW_RAG/     检索底座：关系库(law.db) + 全文库(law_fts.db) + 向量库(vecs.npy/Chroma)
│               检索链：地域判断→查询改写→元数据过滤→多路召回→RRF→重排→上下文→可答性
├─ logic/       业务主体：按环节分层的 Agent 体系 + 后端基础设施
│   ├─ lca_core/       公共内核（配置/LLM客户端/trace/log/脱敏/留存）
│   ├─ user_input/     环节1 用户输入（接入→归一化→安全→去重）
│   ├─ agent_context/  环节2 上下文（滚动摘要→组装→工具回灌→记忆）
│   ├─ retrieval/      环节3 检索适配（接 LAW_RAG）
│   ├─ orchestration/  环节4 编排（plan-execute + 对抗辩论）
│   ├─ evals/          评测（golden set + 报告）
│   └─ web_app.py      FastAPI 网页入口
├─ MCP/         mcpkit：零依赖 MCP 客户端工具包（可选接入外部工具）
└─ docs/        本报告
```

业务层的依赖是有向无环图（DAG，`logic/README.md:355-359`）：`user_input / retrieval / agent_context → lca_core`，只有 `orchestration` 能同时依赖前三者（它就是把它们接起来的那层）。六条硬约定贯穿全项目，其中最关键的两条是"**裁决交给代码，不交给模型**"（该不该辩、引用可不可核、置信度几档全是可复算纯函数）与"**降级不抛异常**"（任何环节失败都退回更弱但可用的结果）。

### 1.3 一次问答的完整旅程

```
用户提问（网页）
  │
  ├─ user_input：附件抽取→视觉转写→归一化→内容安全(一次模型调用判6类含off_topic)→跨轮去重
  │              blocked → 直接拒答收口
  ├─ orchestration 入口路由（保守判定）：
  │   寒暄/澄清→fast(1s) | 法名+条号→strong(SQL旁路) | 单场景→solo | 其余→plan-and-execute
  ├─ plan：模型拆子任务 → 预取检索
  ├─ 逐任务执行（可并发）：retrieval(查询增强→LAW_RAG检索) + agent_context(组装上下文)
  ├─ verify：规则先判零调用收口，未完成时模型复核 → revise
  ├─ debate（仅争议类）：正方→反方→裁判→三道引用闸→代码算置信度
  ├─ finalize：汇总答复 + 出口终检（条号必须映射回命中，否则替换）+ 写一条记忆
  └─ FastAPI SSE：delta 逐字预览 → done 携带终检定稿整体替换
  全程：trace_id/turn_id/session_id 贯穿 span 树与 JSON 日志，落盘前脱敏
```

### 1.4 关键规模速览

| 维度 | 数字 |
|---|---|
| 法规 / 切片 / 向量 | 29,318 / 452,835 / 452,835（512 维 BGE） |
| 国家级 / 地方法规 | 36,186 片 / 416,649 片（地方法规占 90.5%） |
| 语料时效校准匹配率 | 99.05%（29,039 / 29,318） |
| 端到端检索评测 | RRF 融合池 30/30，Top5 26/30（87%，作者 30 题条号级） |
| 业务逻辑离线测试 | 345 项全绿（含辩论 golden 63 条） |
| MCP 离线测试 | 39 项全绿 |
| 主模型 | DeepSeek `deepseek-flash`（思考型） |
| 交付形态 | 桌面 bat 双击 → FastAPI(127.0.0.1:8765) + 单文件网页 |

---

## 2. RAG 检索系统：关系库、向量库与检索全链路

### 2.1 三库分离的数据底座

系统用 `chunk_id` 作为单一主键，把正文、向量、全文索引三者解耦（`LAW_database/README.md:9-24`）：

| 库 | 文件 | 真实规模 | 职责 |
|---|---|---|---|
| 关系库 | `law.db` | 785.5 MB | 正文 + 全部元数据（29,318 docs / 452,835 chunks） |
| 全文库 | `law_fts.db` | 1.03 GB | FTS5 虚拟表：jieba 分词串 + 5 个 UNINDEXED 元数据列 |
| 向量库 | `vecs.fp32.npy` + `vecs.ids.json` | 927.4 MB + 6.8 MB | 452,835 × 512 向量（L2 归一化）+ 行号映射 |
| Chroma | `chroma.sqlite3` + HNSW 段 | 70.8 MB + 989 MB | 权威向量存储 / 重建源 / 降级备份（**在线检索已旁路**） |

`law.db` 核心表（只读查询实测）：`documents`(29,318)、`chunks`(452,835)、`chunk_map`(452,835，绑定向量模型与入库时间)、`doc_effect`(启发式时效)、`official_flk_map`(官方时效校准 29,039)、视图 `v_chunk_full`。`chunks.first_no/last_no` 是条号整数，**83% 切片跨多条**，故精确查询用区间 `first_no <= n <= last_no`。

拆分理由很务实：`law.db` 被建库脚本持续写入，WAL 允许一写多读但不允许两个写者，故 FTS 独立成库；Chroma 连正文都不存，模型换代重嵌时只重建向量侧，关系库一字不动。

### 2.2 向量库：内存精确检索替代 ANN

这是整个检索系统最反直觉、也最关键的设计（`search/dense_index.py:1-24`）：

**核心洞察**：在余弦相似度下，对暴力检索而言 `TopK(q, 子集) ≡ TopK(q, 全库) ∩ 子集` 成立；但对 HNSW 这类近似检索不成立。所以系统**先把元数据定集合，再只在集合内暴力算相似度**。

- 向量矩阵 `M = np.load(npy, mmap_mode="r")`；启动时 `_warm()` 摸一遍页，靠 OS 页缓存承载 927 MB，不占匿名内存（`dense_index.py:70-80`）。
- `mask_for()` 把 Filters 编译成布尔掩码并缓存；`rows_for()` 优先走 sidecar 倒排返回行号。
- `search_with_scores()`：候选行 ≤120,000 时只 gather 这些向量做点积，否则全库 `M @ q` 后用掩码屏蔽（`dense_index.py:223-255`）。
- **实测（作者）**：矩阵乘 27.5 ms + Top50 2.8 ms + 掩码约 1 ms ≈ **30 ms 全库精确检索**；对比 Chroma HNSW 取 2000 池需 1523 ms 且是近似结果。

**side car 标量倒排索引**（`search/meta_index.py`）：不改 embedding，只维护与 `vecs.ids.json` 行序严格对齐的 posting list `field=value → int32 行号数组`。四类字段：validity(5)、category(7)、year(60)、region(67，国家级统一标"全国"，并从省市法规标题抽城市名)。manifest 用 `law.db / ids.json / npy` 三者的 `(size, mtime_ns)` 指纹校验，任一变化即重建，从根源杜绝"行号错位导致静默算错"（`meta_index.py:74-82,141-143`）。实测 139 个 posting，最大 `地方法规` 416,649 行。

**Chroma 的真实角色**：生产检索链路已旁路——`dense_recall()` 优先用 `vindex`（内存 npy），只有 npy 缺失才降级到 `_dense_recall_chroma()`；`chroma.sqlite3` 中 `embedding_metadata = 0`（无任何元数据），印证它不承担过滤职责。它是"权威存储 + 重建源 + 降级备份"。

### 2.3 关系库：FTS5 前置过滤

FTS 库独立于主库（`build_fts_index.py:4-7`），schema v2（`build_fts_index.py:50-61`）：

```sql
CREATE VIRTUAL TABLE chunks_fts USING fts5(
  chunk_id UNINDEXED, seg,
  validity UNINDEXED, category UNINDEXED, region UNINDEXED,
  title UNINDEXED, publish_date UNINDEXED,
  tokenize = 'unicode61 remove_diacritics 2')
```

`seg` 是 jieba 精确模式切分串——不用 trigram，因为 trigram 对"彩礼""工伤"这类 2 字词失效。`UNINDEXED` 列不参与倒排、不花检索时间，让过滤条件写入 FTS 自身 WHERE，`LIMIT` 落在过滤之后（"条件下推"）。作者实测：严条件下 `有效+国家法` 过滤后平均返回 17→30 条，召回 12/18→14/18，延迟 48→32 ms。构建时写临时库再 `os.replace` 原子替换，全量重建约 4.5 分钟。

### 2.4 检索全链路（八阶段）

```
阶段0 地域判断 region_need.decide()        ← 必须在检索之前
阶段1 查询改写 Rewriter.rewrite() → QueryPlan（最多7条子查询 S1..S7）
阶段2 元数据预过滤 Filters（validity=有效 是绝对硬约束）
阶段3 多路召回（6路，单路 k=30）
阶段4 动态权重 RRF 融合 + 位阶/时效乘子 + 保底配额 + 去重（Top40）
阶段5 Cross-Encoder 条级重排（阈值0.50）→ Top5
阶段6 上下文拼接 build_context()（条级展开 + 3000字预算 + 效力注记）
阶段7 可答性 answerability.judge()（域外 refuse → 正文全删）
```

**阶段 0 — 地域判断必须在检索前**（`region_need.py`）。作者实测 30/30 题的融合池都含 ≥3 个行政区域的地方条例（闯红灯 14 省、电梯广告 11 省），"看池子再判断"必然退化成每题都问。判据是"事项 × 问法"两维（19 个 required 领域）：国家层面有无实体规则 + 是否问数额标准。三档 required/optional/none，三层顺序 LLM→规则→语义。**语义层实测分布重叠、不可用，默认关闭**（P 组最高 0.551，N 组"被邻居家的狗咬伤"0.568 实为民法典 1245）。

**阶段 1 — 查询改写**（`query_rewrite.py`）。五步：规范化(NFKC)→要素抽取（条号含中文数字、107 个法规简称、32 个地域词、时间）→术语归一→意图与形态判别（article/term/colloquial/mixed）→生成最多 7 类子查询：

| 路 | route | 权重 | 用途 |
|---|---|---|---|
| S1 | vector | 1.0 | 原句 |
| S2 | vector | 1.3 | 术语归一后（贴法条措辞） |
| S3 | bm25 | 0.9 | 关键词走 FTS5 |
| S4 | exact | 2.0 | 法规名+条号直查 |
| S5 | scoped | 1.5/0.6/1.6 | 点名法规内检索/旧法低权/替代法高权 |
| S6 | vector | 1.2 | 判例意图 |
| S7 | concept | 1.1/0.7 | 概念化改写（14 条 concept_map） |

概念化改写的反直觉结论：目标端不能写概念名（"侮辱罪诽谤罪"掉到 680 名），必须抄法条原文（"公然侮辱他人捏造事实诽谤他人"回到 246 名），因为向量对齐的是文本。效果：融合池 25/30→30/30。

**阶段 3 — 六路召回**（`hybrid_search.py:284-434`）：`dense_nat/dense_loc`（国家法/地方法规拆路，国家法 k=30 给满、地方 `max(8, k//3)`）、`bm25`（泛词 DF<0.10 过滤后走 FTS MATCH）、`bm25_t`（前5词逐词检索做词级 RRF）、`cpt_bm25/cpt_dense`（概念路，向量只取国家法）、`exact`（法规名+条号区间 SQL）、`scoped`（点名法规内检索）。

**阶段 4 — 动态 RRF 融合**（`hybrid_search.py:493-633`）：形态决定 BM25/Dense 权重（article 0.8/0.2、term 0.6/0.4、colloquial 0.2/0.8、mixed 0.5/0.5），每路贡献 `weight/(60+rank+1)`。融合后乘时效系数（尚未生效 0.85、被取代 0.90、已修改 0.92）与位阶 boost（宪法/法律 0.18、行政法规 0.10、司法解释 0.08），条号命中 ×3.0、点名法规 ×1.6。按各路权重比例分配保底名额，防止"某路贡献 30 条时把 BM25 第 4 名挤出池"。融合池取 Top40 而非规范 30。

**阶段 5 — 条级重排**（`rerank.py`）：默认 `BAAI/bge-reranker-base`（large 慢 3.2 倍且阈值 0.55），max_length=512、batch=8、阈值 **0.50**。核心是**把 450 字切片按「第X条」拆开逐条打分**（`split_articles()`），解决长切片稀释——1084 条所在切片整块 0.5249（被 0.55 枪掉），单独 1084 条 0.7213。排序键是 `(位阶档, -rank_key)`，条号/点名法规加成**不掺进分数**（阈值仍解释相关性概率）。`auto` 模式在"法名+条号+exact命中"时完全跳过 cross-encoder（17.6s→0.13s，但评测集 0/30 触发）。`_fill_aspects()` 为复合问题每个 aspect 补一条。

**阶段 6-7 — 上下文与可答性**（`context.py` / `answerability.py`）：条级展开时优先用重排算出的 `_best_seg`，处理引导段归属与切片边界截断；排序**必须沿用上游 rank**（按 score 重排会抵消位阶判断）；3000 字预算整条丢弃不截半句；附效力注记（地方条例仅区域内有效、上位法优先等）。可答性判定用实体覆盖 + 词距窗口 4（域外题分数落差反而更大 0.351，不能用分数判），`refuse` 时**一条正文都不给**（上下文从 3000 字压到 227 字），从 prompt 层杜绝"语气确定地援引错误法律"。

### 2.5 检索质量与关键结论（作者实测）

30 题条号级评测：Dense 单路 70%、BM25 单路 43%、**RRF 融合池 30/30（100%）**、**端到端 Top5 26/30（87%）**、Top1 15/30。召回均 646 ms、重排均 4.95 s、端到端 5.6 s。

720 候选 / 63 真答案的重排标定给出关键结论：AUC 0.7042，真答案均分 0.7056、非答案 0.4648，但真答案最高分−假答案最高分的中位仅 −0.0002；**池内有真答案时纯分数 Top5 = 100%**。即"重排不是当前瓶颈——只要召回把真答案带进池，100% 放进 Top5；剩余不确定性全在谁第一"。≥0.99 档精确率仅 35%，说明高分段密集。

已知局限：重排 query 未概念化（5 道丢题 3 道在池内第1却被阈值拦）；无时间维度（语料 30.7% 非现行版本但无"行为时间"字段）；短查询相似度分布被压缩在 0.41–0.52（bge-small 区分力有限）；条号前引导段不参与打分；地方条例少数冲 0.99 成错误 Top1。

---

## 3. Agent 体系：用户输入层、记忆与上下文、范式与组件

### 3.1 用户输入层（`user_input/`）

**职责**：多格式接入 → 归一化 → 内容安全（含领域判定）→ 去重，输出"干净、完整、可审计的纯文本，正文一个字都不删"。查询改写不在本层（在 LAW_RAG）。只依赖 `lca_core`。

**LangGraph 数据流**（`graph.py:29-62`）：

```
START ─ collect ─(需视觉且可用)─ vision ─┐
         └─(否)───────────────────────────┤
                              assemble ─ guard ─(拦)─ reject ─END
                                            └(放行)─ dedup ─ finalize ─END
```

一个关键顺序：**vision 在 guard 之前**——"图片里的文字也是用户输入，同样要过安全检查；如果先拦后读图，一张写着违规内容的截图就能绕过去"（`nodes.py:8-9`）。门面 `EntryLayer` 对外只暴露 `run()` / `trace()` / `stats()`。

**归一化三条硬规矩**（`normalize.py:1-12`）：不丢字、保序（用户原话在前、附件按上传顺序、视觉块跟对应附件）、留痕（每段带 `【附件1｜合同.docx｜Word｜3120字】` 来源标记）。查重用**重叠系数**而非 Jaccard（后者对补半句敏感）。曾踩坑：把 SHA1 指纹（恒40位）当长度用，"谢谢"被判成40字。

**内容安全：从词面直拦改为模型判意图**（`guard/`）。这是本层最重要的设计决策。旧版硬词表命中即拦，误杀真问题（"办假证的后果呢"被当索要渠道），且为豁免要维护几十条语境规则——本质是"用正则模拟读整句"。现在词表只做两件事：**最便宜的召回器**（决定送审范围）+ **给模型的注意力提示**。链路：

```
Aho-Corasick 词表扫描(TrieMatcher, O(文本长度)) → 逐句送模型判意图(唯一决策点)
  → 6类 verdict: legal_consult / illegal_request / self_harm / off_topic / chitchat / ambiguous
  → 统一结论: 安全违规(REPLY_BLOCK) > 领域不符(off_topic) > review > 放行
```

- 抗混淆：`fold()` 做 NFKC+小写+去空白/零宽/中性符号，"杀 人""杀·人"都能命中。
- 省钱三招：8 句一批、句级 sha1 LRU 缓存(4096)、置信度<0.55 的 block 降级为 review。
- 提示词纪律："提及犯罪≠想犯罪""命中词不构成违规证据""寒暄不是语义不清""领域判定宁放过不错杀"。
- **off_topic 是第六个类别**，复用同一次模型调用与同一份 JSON——"多一个字段而已"，不额外花钱、不产生第二套口径、模型不可用时两者一起降级。`LCA_DOMAIN_THRESHOLD=0.75`，低于此值放行（0.4 把握不拒一个真法律问题）。
- 降级三档：`fail_open`（默认，放行+标记 unverified）/ `fail_review` / `fail_closed`。默认 fail_open 的理由："法律场景误拒的代价（当事人求助无门）通常大于漏放"——这也是撤掉词面直拦的直接后果（没有模型就没有拦截）。

**附件与视觉**：Word 用标准库 zipfile+XML（不依赖 python-docx），PDF 依次试 pymupdf→pdfplumber→pypdf，无文字层页标 `needs_ocr`。视觉端点另配（DeepSeek 无视觉能力，`VISION_MODEL` 指向 qwen-vl/glm-4v），`VisionAnalyzer` 只做"事实转写+意图识别"，提示词铁律禁止给法律结论。

### 3.2 记忆与上下文（`agent_context/`）

**职责**：回答"模型这一轮到底看见什么"。LangGraph 图：`prepare → llm →(要工具且轮数未用尽)→ tools → llm`，工具轮数用尽插 `wrap_up` 强制不带工具收口。

**一条铁律：系统提示词绝不丢失**（`README.md:15-31`）。`messages[0]` 永远是 `system.md` 逐字原文——部分端点只认第一条 system，第二条被忽略甚至 400。压缩只能动历史，且摘要**拼在正文之后**而非另起 system 消息。`system_hash`（sha256 前16位）写进统计与存档，便于事后核对"那轮用的哪版提示词"。

**滚动摘要机制**（`context.py:129-272`）：组装顺序固定三段 = `[0] system+摘要` → `[1..] 最近5轮完整对话` → `[-1] 本轮提问+RAG原文`。

- **出窗即压，不按长度阈值**（`context_keep_recent=5`）：阈值要估 token，估错要么白压要么爆窗；按轮数压规则确定可测。
- **分段摘要**：每次压缩新增一段、带独立 `summary_id`、只压一次；段数累计超 `context_summary_max_chars=1200` 时把旧段合并一次，最近一段保持原样（细节最要紧）。旧段合并时只打 `superseded_by`、不删关联行——可反查"第3段摘要覆盖哪几轮"。
- 摘要失败降级本地拼摘要并打 `summary_fallback` 标记——"宁可摘要糙，也不能因摘要模型挂了卡死整轮"。
- **完整回放**：一轮还原为"用户问题→工具调用→工具返回→答复"完整序列（只回放问答会重复检索或忘掉已确认事实），但**当轮 RAG 原文不回放**（已在答复里，重放撑爆窗口）。`_repair()` 丢弃无归属的 role=tool、补齐声明过却没结果的调用——"这两件事不做就会 400"。

**MemoryStore 存档格式**（`memory.py`）：`<root>/index.db` 关系库 + `<root>/<session>/{turns.jsonl, summary.json, meta.json}`。**JSONL 是最后一道保险**（追加即写、断电只毁一行、cat 可核对），SQLite 负责关系查询，双写且库行数少于文件时自动回填自愈。永久删除 = 目录 + 关系库 + 内存缓存三样同时删（否则"删完模型仍记得"）。`session_dir(create=False)` 默认不建目录——"以前查不存在的会话也会建空目录，删除后读一次又复活"。

**工具回灌**（`tools.py`）：`ToolLike` Protocol 定义最小契约（name/description/schema()/invoke）。对 MCP 用**鸭子类型探测**（`specs/tools/to_function_schema/call_text`），不硬 import mcpkit——"换台机器没有就整层起不来"的问题被规避。工具失败也返回一条文本 `[工具执行失败]…`，"错误吞掉反而让它继续瞎猜"。

**每轮只写一条记忆**：子任务 `remember=False`，只有最终答复落盘——"否则滚动摘要会被拆碎，5 轮窗口失效"。

### 3.3 Agent 范式与组件（`orchestration/`）

**总范式：plan-and-execute**。状态图（`graph.py:66-156`）：

```
intake ─(拦)─ reject ─END
   └─ plan ─ dispatch ─(有任务)─ execute ─┐
                  ▲                        │
                  └────────────────────────┘
                  └(队列空)─ verify ─(未完成可重试)─ revise ─→ dispatch
                                    └(完成/轮数用尽/时间不够)─ _exit ─[够条件]→ debate → finalize ─END
```

**入口五条路**（保守判定，任何不确定交回完整链——"误判的代价是漏答一个真问题，比多花40秒严重"）：

| 路径 | 触发 | 模型调用 | 实测 |
|---|---|---|---|
| reject | 安全违规/领域不符 | 0 | 入口收口 |
| fast | 寒暄/"你能做什么" | 0 业务调用 | 1 s |
| strong | 法名+条号可精确查 | 1 | SQL旁路，5.1s |
| solo | 单场景咨询 | 1 | 追尾案 20s / 3.1k tok |
| plan | 其余（多子问/比较/评断） | ≥3 | 25 s 起 |

`solo` 的排除标记含**评断词（胜诉/能赢）**——"价值恰在辩论，solo 没有 task_type 永远不辩，必须留完整链"。两条旁路都失败即回落 plan。

**节点分工**：plan 只拆任务不执行；`needs_rag` 是任务属性而非流程默认动作（"梳理时间线/列材料"不该检索，硬检索会灌无关法条带偏答复）；execute 批内并发但不写记忆；verify 判完成度但不修内容；revise 重置 pending 带 hint 但不重规划；finalize 才生成答复+写记忆+出口终检。

**verify 模式**：`verify_rules()` 零模型校验，看可观察事实判假完成——无产出/产出<20字/要法条却零命中/**答案自称未完成**。`verify_mode=auto`：规则先判，"全完成"就零模型调用收口，只有"未完成"才请模型复核一次。实测把这项从 43.8s/3300 推理 token 压到 **0s**。刻意不收"待确认"（那是正常事实项）。

**并发模型**：任务批内 `ThreadPoolExecutor` + `copy_context().run()`——ContextVar 不跨线程，不继承会**静默丢 trace**。检索走串行闸 `_SEARCH_LOCK`（Chroma/BGE 非线程安全），并发只发生在等模型。合并顺序固定为提交顺序，token 回主线程顺序累加。`_prefetch()` 规划后一次性并发预取所有检索词，把检索等待挪出串行链路。

**对抗辩论（仅争议类问题）——五步子图**。模块分层刻意：`types/trigger/citations/converge` 四个纯函数模块，`roles.py` 是唯一 import LLM 的地方，`graph.py` 五步线性执行；`__init__.py` 故意不 import roles/graph，避免纯数据契约拉起模型链。

```
advocate(正方只构建论证) →① challenge(反方只攻击不给结论) →② judge(裁判只画争议地图，无胜诉率字段)
  →③ verify_citations(机械闸门) → converge(代码合并/降档/降级)
```

- **五条件全满足才触发**：任务类型∈{争议焦点分析,胜诉概率评估,风险提示}、检索未降级、命中≥2、剩余token≥6000、剩余时间≥50s。判定顺序便宜确定→根本→动态，降级原因永远是最根本的那个；不辩原因写进 flags。
- **三道引用闸夹在 Agent 之间**（不是最后统一扫）：①正方论点引用不在 hits 整条丢；②反方攻击按严重度分流（致命/重大无据整条丢，轻微保留标 verified=False）——"不可信的强攻击比没有更危险"；③裁判争议点无交集则剔除。出口终检 `article_span()` 解析条号区间，映射不上的换成"一般性法律规则"，**只换引用不删句子**，绝不吐方括号占位符。踩过的真坑：旧版 `cn_number()` 解析带"第/条"的 Hit 恒失败导致"法名对就放行"；零命中时早退放过最该检的场景。
- **置信度代码计算**：裁判自报档位为起点，致命争点/丢弃攻击>2/有效论点<2 各降一档，到"低"为止——可复算，"同一条 trace 重放档位必须一样"。
- **反 sycophancy 三条**：不传正方 confidence 给反方、反方温度 0.1<正方 0.3、可换模型；裁判数据结构里没有胜诉率字段，"想给也给不出"。

**提示词体系**（`data/prompts/`，按 mtime 热更新）：plan.md（10条拆分原则）、answer_case/knowledge.md、debate_advocate/challenger/judge.md（含正反例与硬约束，如反方"一个字的认可都不写"）、synthesize.md（第8/9条：召回为空不得写法名+条号、不输出内部占位符）。

### 3.4 检索适配层（`retrieval/`）

把 LAW_RAG 包成上游可吃的形状，**不重写检索算法**，只做四件事：查询增强、元数据过滤、路径适配、结果归一与降级。

- **LawRAGEngine**（`engine.py`）：惰性 import + sys.path 注入 + 双重检查锁防重复加载模型；缺依赖返回 degraded 不抛异常。**地域全局规则**：没说地区→category 白名单挡住 26550 部地方法规（占90.5%）、`auto_relax=False`；点名地区→全国路（剥掉地名防 Rewriter 反向覆盖）+ 地方路合并，地方保底 1/3 席位。三状态严格区分：`skipped`（故意不检索）≠ `degraded`（引擎坏）≠ `hits=[]`（成功但没命中）。
- **查询增强**（`query_enhance.py`）：纯规则零调用。伤情/交通/劳动主题补法名与争点词（解决"鼻子流血"字面匹配不上导致的跑偏）；地域只认明确地名；时间识别放行已废止法、排除尚未生效。
- **强实体 SQL 旁路**（`exact.py`）：认"法名+条号"（民法典577条），**不认裸条号**（不同法律条号撞车）；直查 SQLite，不加载向量/BM25/Rerank/planner。实测完整链 78.2s → 一次查询。
- **缓存**：按 `(query, top, allow_superseded, mixed_time)` 进程内 FIFO 缓存，**降级结果不缓存**（"下次可能就好了"）。

### 3.5 测试与评测

**345 项离线测试全绿**，全在 import 时设 `LCA_OFFLINE=1`，`ChatClient` 离线拒绝创建真实客户端——跑测试零 API 费用。分布：user_input 36 / agent_context 26 / retrieval 29 / orchestration 30+63+6+23 / 跨层 tests 124。

**评测三层**：`run_debate_eval.py`（63 条 golden，规则层必须通过才保留辩论分支——"辩论分支的存在以规则层零回归为前提"，`--live` 才调模型）；`run_text_eval.py`（端到端 6 条题集，支持 `--only/--recheck/--audit`）；`run_capability_eval.py`（能力评测带 trace）。

一条刻在 README 里的方法论教训：`fabricated_citations` 曾恒为 0（拿改写后的答案反推"编了几处"），快速路径曾显示 0 token（统计没包 `T.turn()`）——"**指标恒为 0 最危险的地方不是少报，是它长得像证据**"。

---

## 4. 后端基础设施：追踪、日志、FastAPI

### 4.1 全链路追踪（`lca_core/trace.py`，881 行）

**职责**：把"一个用户轮次的所有动作"从散文式 trace 升级为**结构化 span 树**，回答四类线上排障问题：调了几次模型/花了多少 token/钱花在哪；法条谁检的、检什么词、命中几条、是否降级；上下文塞了几轮、摘要多少字；哪个子任务重试、为什么。

**数据模型**：一条事件一行 JSON，字段 `span_id / parent / stage / name / status / ms / attrs / error / trace_id`。`stage` 覆盖 `turn / user_input / retrieval / agent_context / orchestration / llm / tool / memory`。真实样本：

```json
{"trace_id":"tr_79ea5c84b8164329","span_id":"sbc8afd71","parent":"s8436349c",
 "stage":"llm","name":"complete","status":"ok","ms":988.0,
 "attrs":{"model":"deepseek-flash","prompt_tokens":677,"completion_tokens":54,"reasoning_tokens":7},"error":""}
```

**三个标识贯穿全程**：`trace_id`(`tr_`+16hex)、`turn_id`(`t_`+12hex)、`session_id`(`web-`+8hex)，由 Web 入口 `_new_ids()` 生成后写进 contextvar，trace 与 log 共用，前端 `/api/trace` 按 trace_id 查询。

**关键机制**：

- `Span.__enter__/__exit__` 维护父子树；`__exit__` 返回 False——**埋点只记录，绝不吞业务异常、不改变控制流**。
- `span()/event()` 模块级 API 从 contextvar 取当前 trace；**无 trace 时返回全局 `NULL_SPAN`**（实现完整空协议，所有方法返回 self），业务代码零判空。这落地了硬约定"埋点绝不打断业务"。
- `span()` 中途补信息：`set(**attrs)`（拿到响应后填 token）、`fail()`、`degrade()`、`skip()`——skip 与失败刻意区分。
- `turn()` 上下文管理器：一轮的边界；已在轮内（编排调下层）只加子 span 不另开文件；支持调用方预生成 trace_id 传入——即使这一轮在起 trace 前就炸了，日志和 trace 仍对得上。
- `use_trace(trace_id)`：为 LangGraph 换线程导致 contextvar 丢失兜底，按 id 从注册表捞回，**刻意不动当前 span**（否则每个节点变根节点、调用树散架）。

**落盘与脱敏**：`Trace.save()` 写 `.data/traces/<日期>/<trace_id>.jsonl`，每行先过 `redact_obj()`，追加一行索引到 `index.jsonl`（含 llm_calls/tokens/rag_calls/events）。全程吞异常——"宁可丢一条 trace，不能丢一次答复"。`TEXT_KEYS` 10 个正文类字段默认只记 `<N字>`（`LCA_TRACE_TEXT=0`），但**错误与降级原因照实记**（它们是系统自己产生的话，压成占位符就白记了）。

**token 归集**：`Trace.summary()` 按 stage 聚合，仅 int 类型才累加避免 None 污染。rag 桶只认 `name=="search"`，且 `skipped`（任务不需要）与 `cached`（重试复用）**都不算新检索**——否则"3任务里1个要法条"会被读成"检索5次"，与业务层 `FlowStats.rag_calls` 对不上账。推理 token 单列（同样计费，不单列就解释不清"回答300字却花3000token"）。成本按 `LCA_PRICE_INPUT/OUTPUT` 自算。

**CLI 七子命令**：`list` / `show` / `tree`（按 parent 还原调用树画 ├─/└─）/ `stats` / `clean`（删过期并裁索引）/ `prune`（联合轮转，默认只出清单）/ `logs`。`load_trace()` 能从磁盘回读——内存注册表上限200且重启即空，而排障常是"昨天报错今天来看"。

### 4.2 日志体系（`lca_core/log.py`，217 行）

**职责**：统一所有进程的日志入口，解决旧日志"无级别、进程停即丢、**不带 trace_id**导致与 trace 两边各有线索却无法互查"的痛点。

**机制**：标准库 logging + `RotatingFileHandler`（默认10MB×5），`_JsonFormatter` 产出 `ts/level/logger/event/message/trace_id/session_id/turn_id/attrs/stack/error`，message/attrs/stack 全过脱敏。`_ContextFilter` 从 trace.current() 自动补关联 id，**挂在 handler 而非 logger 上**——子 logger（如 `lca.web`）冒泡到父 handler，挂 logger 对子 logger 无效。

**双向互查**：日志 CLI 没有独立入口，挂在 `python -m lca_core logs` 子命令上（`trace.py:836-876`），扫 `lca.log*`（覆盖轮转文件），支持 `--tail/--level/--event/--json` 与 trace_id 精确过滤——与 trace 用同一个 trace_id 互查。Web 层：access 中间件只记 method+path（**不记 query，里面可能有用户问题文本**），500 响应体回传 `{"error":..., "trace_id":trid}`——前端拿到错误能直接反查。

**事件三件套**：`turn.start` / `turn.done`（ms/answer_chars/flags）/ `turn.error`（exc_info=True），加 `server.start` / `server.warmup_failed` / `server.bind_failed`。

### 4.3 FastAPI 服务层（`web_app.py`，773 行）

**形态**：随 bat 启动、监听 `127.0.0.1:8765` 的单进程应用，显式关掉 docs/redoc/openapi（本地桌面工具不需要对外暴露 API 文档）。

**AppState 与预热**：进程内共享状态，agent 与检索索引只建一次。warmup 在 `lifespan` 里丢后台线程（不阻塞 uvicorn 起监听），幂等闸门 `warmup_started`。live 模式构造 LegalAgent 后**主动调 `retriever.warmup()`**——不做的话首个真实请求要现场加载 900MB 索引并花约4s构造"全国法"掩码；现在这笔开销发生在后台，页面 ready 前只显示初始化中。`status()` 的 `sse` 字段是给前端识别旧服务进程的版本戳（旧进程没这个字段）。

**九个路由**：

| 路由 | 方法 | 要点 |
|---|---|---|
| `/`、`/index.html` | GET | FileResponse，`Cache-Control: no-store` |
| `/favicon.ico` | GET | 204 空响应避免404噪声 |
| `/api/status` | GET | ready/mode/model/retrieval/init_error/uptime/busy/sse |
| `/api/sessions` | GET | 会话列表（首问摘要/轮数/更新时间） |
| `/api/history` | GET | 缺 session 返回400；读 turns.jsonl 末 N 行 |
| `/api/trace` | GET | 内存注册表优先、磁盘 JSONL 兜底；不存在404 |
| `/api/stream` | GET(SSE) | 流式问答，见下 |
| `/api/new` | POST | 生成新 session_id |
| `/api/session/delete` | POST | 永久删除，纵深防御见下 |
| `/api/chat` | POST | 非流式兜底，`asyncio.to_thread` |

**SSE 两段式流式与出口终检冲突的解决**（最精巧的一段）。流式 delta 推的是 synthesize 逐段吐出的**预览文本**，但编排层还有出口终检会把映射不上的条号改写、追加免责声明——预览可能含终检后会修正的编造条号。解决：`done` 事件携带 `_payload_of(out)`，其中 `answer` 是**终检后的定稿**；前端收到 done 就移除预览气泡，用定稿重建一条完整 ai 气泡。既保留"字立刻蹦出来"的体验，又保证用户最终看到的是正确的版本。服务端细节：`asyncio.Queue` + `loop.call_soon_threadsafe` 跨线程投递；首段先 yield status（"排队中"若 chat_lock 锁住）；15s 超时 yield ping 防断连；响应头 `X-Accel-Buffering: no` 禁缓冲。

**会话历史：磁盘即真相源**。网页重启后界面空白但模型记得上文，因为记忆在磁盘而界面只从 sessionStorage 恢复。这些函数全部只读、不调模型、读失败当空。`_list_sessions()` 只读 `turns.jsonl` 第一行取摘要；`_iso_ts()` 在服务端把浮点秒转 ISO——"前端同时处理浮点秒和 ISO 字符串迟早出 1970 或 NaN"。

**永久删除的纵深防御**（全服务唯一不可逆操作）：①路径按 `MemoryStore.key` 归一化，`..`/嵌套/根目录本身全拒；②`chat_lock.locked()` 时拒绝（turns.jsonl 正在追加）；③`src.resolve().parent != root.resolve()` 判非法；④删后三重清理——`rmtree` + `forget_cached()`（清内存缓存，否则同进程模型仍"记得"）+ `_purge_relations()`（只删目录的话下次 `load_turns` 会从关系库把"已删"对话读回来，成了假动作）。返回 409（忙碌）/400（其余）区分。

**启动细节**：`_free_socket()` 从 8765 起逐个 bind 12 个端口，**先占住 socket 再交给 uvicorn**（`server.run(sockets=[sock])`），消除"检查空闲→被抢走"竞态。写 `web_url.txt`/`web_pid.txt` 供 bat 轮询，退出时 finally 清理。请求校验宽松（非法 JSON 当 `{}`、非法整数回默认值——"别把 500 抛给前端"、"避免 422 破坏前端"），text 上限 2万字。两个 bat 用 `where python`（PATH 命中 `D:/Python`，带全套检索依赖）+ `y` 确认防误扣费 + `start /min` 后台拉起 + 轮询 url 文件 + Windows 原生 `start ""` 开浏览器（Python `webbrowser.open` 在该环境静默失败）。

**前端要点**（`web/index.html`，1177 行单文件离线）：模式徽章与费用警示；Markdown 渲染 `md()` **先 `esc(src)` 再按行解析**（先转义再构造标签，防 XSS）；EventSource 消费 status/delta/done/failed，delta 节流每200ms 重渲染；localStorage 存 session id、sessionStorage 存最近30条消息；历史侧栏按天分组+关键词过滤+删除二次确认；trace `<details>` 首展开才懒加载 `/api/trace`；flags 按正则标红。

### 4.4 配置与 LLM 客户端

**配置**（`config.py`，399 行）：优先级 进程环境变量 > `.env` > 代码默认。不引入 python-dotenv，自己解析30行（支持注释/export/引号/行尾注释）。`Settings` 分八组：模型端点、安全与领域门、去重、图片附件、上下文层、生成预算、路由子图、预算开关。多别名取值（`MODEL_NAME/LLM_MODEL`、`OPENAI_API_KEY/LLM_API_KEY/DEEPSEEK_API_KEY`）。`thinking` 显式值优先，否则按模型名猜 flash/reason/think/r1。

`latency_budget_ms` 的注释是"实测驱动配置"的范本：早期写15s导致每步都判超预算、辩论分支从未触发，后改为实测值+余量的300s，且是软目标（只打 `latency_over` 标记不中断）。

**LLM 客户端**（`llm.py`，455 行）：不用 openai SDK（"换台机器就没了"），httpx 手写 OpenAI 兼容客户端。思考模型三条处理：①推理 token 占 max_tokens，`finish_reason=length` 且正文为空时自动翻倍重试（上限8192）——"截断比慢严重得多，用户看到的是一份断掉的法律意见"；②`reasoning_content` 不回传（官方要求+一轮几百token，留历史等于重复付费）；③不支持 `tool_choice=required`，自动退回 auto。SSE 解析 `choices[].delta.content` 逐段回调并收集推理 token。方言回退：400+response_format 剥参数重试、400+tool_choice 退 auto。`parse_json_loose()` 处理围栏/解释/尾随逗号。`LCA_OFFLINE=1` 拒绝创建真实客户端，保证测试零费用。

### 4.5 脱敏与留存

**脱敏**（`redact.py`，165 行）：核心策略"**内存保留原文（当轮分析用），落盘脱敏（长期留存用）**"——入口脱敏会让律师看不到"欠了几个月、哪天离职"，真正风险在 `.data` 被反复读取。脱敏是可逆手工核对（`138****8000` 一眼看出尾号），不是哈希。7条正则先长后短先特异：身份证→手机→银行卡→邮箱→车牌→案号→详细门牌。**刻意不遮**姓名、省市县、日期、金额（管辖与时效要用、金额是争议标的）。幂等（二次跑不变）；`set_ner_hook()` 可注入 NER 处理正则认不出的描述；`LCA_REDACT=0` 显式排障出口。已知代价：16–19位连续数字一律按卡号遮，18位订单号也被遮——有意偏保守。

**留存**（`retention.py`，379 行）：三件事按破坏性递增——按天轮转（trace 14天/memory 90天/sessions 14天）、按量兜底、索引同步裁。三条安全约束：默认只出清单 `--apply` 才真删；只在认识自己的目录动手（日期格式/会话目录校验）；删失败不中断。今天 trace 与今天活跃会话永不删。**不裁剪 turns.jsonl 中间轮次**——裁掉会让摘要的 `through_index` 对不上，宁可整块删。

---

## 5. MCP 工具层与数据资产

### 5.1 MCP 工具层（`mcpkit`，零依赖 MCP 客户端）

**定位**：把任意 MCP 服务（HTTP 或 stdio）包装成"一个 endpoint = 一个实例"的轻量客户端，并提供可选 LangGraph 适配，让 MCP 工具与框架自带工具混用。包名 `mcpkit` v1.1.0，`dependencies = []`（内核零第三方依赖），LangChain 是 optional。三层结构：`MCPAtom`（单元）→ `MCPHub`（多服务路由）→ `McpToolkit`（工具→LangChain）。设计目标：通用、原子、零依赖、好嵌、省额度。`import mcpkit` 不产生任何网络行为。

**传输层**（`transport.py`）：向上只暴露 `rpc(method, params)`，屏蔽 HTTP/子进程差异。协议版本 `2025-06-18`。`HttpTransport` 支持 Streamable HTTP（含 SSE 双解析：`text/event-stream` 按 `\n\n` 拆块、抽 `data:` 行、按 id 匹配回包），自动回传 `Mcp-Session-Id`，500/502/503/504 指数退避重试，错误码归一化（401/403→AuthError、429/5xx→TransportError、其他4xx→ProtocolError）。`StdioTransport` 用 Popen 拉起服务、单管道串行锁、后台收 stderr 保留最近100行、close 先 terminate 再 kill。只实现 MCP tools 能力的 initialize/tools/list/tools/call。

**客户端内核**（`client.py`）：`ServerConfig`（transport 按配置形状推断，支持 `${VAR:-default}` 环境变量展开）→ `MCPClient`（惰性握手，首次调用才 initialize 省配额；call() 把 content[].text 尝试 json.loads、isError 抛 ToolError；call_text() 按 max_result_chars 截断并剔除顶层元数据——"不把 Agent 上下文和配额一次烧掉"）→ `MCPHub`（按服务名路由）。

**工具描述层**（`tools.py`）：只做描述不做调用。`normalize_schema()` 修补 union type、幽灵必填项；`safe_tool_name()` 把中文/非法名转成合法唯一可逆的 LLM 名（纯非ASCII退化成 `tool_<hash>`）；`ToolSpec` 产出 OpenAI function schema / LangChain args_schema / system prompt 文本，按句读边界截断描述（不从半句切开）。

**原子客户端**（`atom.py`）：`atom.tool("xxx")` 可单独挂进任意图；`clone()` 造独立会话给并发分支；`tools(name_prefix="law_")` 命名空间隔离避免宿主同名工具打架。

**LangGraph 适配**（`langgraph_adapter.py`）：`build_args_model()` 用 pydantic create_model 生成 args_schema 并保留"合法字段名→服务端原始参数名（如中文键）"反查表；`McpToolkit.tools()` 产出带 func+coroutine+metadata 的 `StructuredTool`；工具出错默认返回 `{"error":...}` 而非抛异常，让模型看到错误自行改参重试；`as_langgraph_node()` 产出可直接 add_node 的异步函数。测试 `test_mixed_toolnode` 把本地 `@lc_tool` 与 MCP 工具放进同一个 ToolNode 在真实 StateGraph 跑通——"鸭子类型可混用"最硬的证据。

**CLI 与实例**：六个子命令 servers/ping/tools/schema/call/text，配置优先级 `--inline > --config > MCP_CONFIG > 默认 wenshucha.json`；`ping` 只握手列工具名、明确"不耗业务配额"。预置实例是文书查（SinoVerdict）：`https://mcp.wenshucha.com/mcp`，四工具 `search_judgments / get_judgment / verify_case_number / verify_quote`，公开测试 Key 每IP每天20次、全文最多5篇。`verify_*` 被设计成"反幻觉闸门"——引用案号/判词前先核验。服务端主动声明数据边界（`_coverage`：记录数≠案件数、正文非空率约91%、referee_result 非权威），mcpkit 默认剔除该字段，形成配套。

**与业务逻辑的衔接**（关键）：`mcpkit` 不在 `logic` 的依赖清单里，`agent_context/tools.py` 必须在"不硬 import mcpkit"前提下接纳 MCP 工具。做法是鸭子类型探测：`ToolBox.schemas()` 依次探测 `specs/tools/tool_specs/list_tools/get_tools`（命中 `MCPAtom.specs()`），`_normalize_schema()` 优先调 spec 的 `to_function_schema()`（mcpkit 天然产出 OpenAI function 格式）；`_call_source()` 探测 `call_text/call/invoke/...`（命中 `MCPAtom.call_text`）。**mcpkit 侧并未实现 ToolLike 的 schema()/invoke()，却能被原生接纳**——耦合点集中在 getattr 属性列表，换工具源不动主流程。这是"契约文档化 + 结构探测"而非"接口继承"的解耦范式。

### 5.2 数据资产：从官方全量语料到可回滚双存储

**采集**（`LAW_database/README.md:55-83`）：国家法律法规数据库 flk.npc.gov.cn 全量接口。接口从前端 Vue SPA 的 JS 逆向得到（`/api/` 被前端路由接管，直接请求只返回 HTML 壳）。`POST /law-search/search/list`，分页字段是 `pageNum/pageSize`（传错静默返回默认20条），pageSize 实测可到1000，全库 31,436 条 × 32 页约2分钟拉完。官方库是**版本级**的：旧版本标"已修改"而非"已废止"（专利法2008版=已修改、2020版=有效；合同法/物权法=已废止；民法典=有效）。

**清洗与切片**：450字符/重叠60，29318篇→452835片。标题归一化踩坑量化：文件名残留 `_` 3757处、`+` 35处，清理前 L4 匹配3814条、清理后降到4条、L1升到94.0%。条号 `artnum.py` 按正文顺序重解析、剔交叉引用，修复25.5%错误区间、改正27112片（6%）、倒挂清零。

**时效校准**（核心质量环节）：两层来源——`doc_effect`（启发式找废止/修改信号）+ `official_flk_map`（官方校准），最终 validity = 官方值 ∪ 启发式值。匹配分级：L1 完全匹配27540、L3 多版本按日期择一1492、L4 模糊唯一4、L4w 只登记3、未匹配279。累计订正2602部（有效→已废止2142、有效→尚未生效48等）。**匹配率99.05%**。校准暴露启发式的"版本盲区"——342部误判废止中326部 evidence 就是自身标题；未改 build_effect.py 逻辑（"改造成本高于收益"），靠"重跑自动跳过已校准 doc"防止回退。

**质量报告**（`official_verify_report.json`）：official_total 31436 / local_total 29318 / matched 29039 / match_rate 0.9905；verdicts 一致19804、兼容7290、无时效字段1897、冲突48（全为"有效→尚未生效"）。`official_verify_review.csv` 只有表头（弱命中0条需人工核对——积极信号而非文件损坏）。

**可信度边界**（诚实写进文档）：①279部未匹配全是指导性案例（官方库不收录案例，属预期）；②1104部"官方已修改但本地保留有效"——都是现行有效文本、不影响检索正确性，未细分新旧版（拆分会牵动5812部已归类记录，暂不做）；③1897部官方标"无独立时效"（修改/废止决定类）；④48部冲突已订正；⑤检索层 validity=现行有效 是绝对硬约束，分层放宽时 validity 永不放；⑥只收中国现行法，域外问题必须拒答，判据落在实体覆盖而非分数。

**数据资产可用性旁证**：30题条号级评测 RRF 融合池 25/30→30/30、重排 Top5 22/30→26/30；两个已修复数据缺陷——条号区间25.5%错、部分条文无切片覆盖（《消法》55条修复前返回0条）。

---

## 6. 横切设计哲学与工程经验

把四个子系统的设计原则抽出来，这个项目的工程哲学高度一致，可概括为六条：

**1. 错误成本优先于召回率。** 法律场景里"给出错误法条"比"少答一点"严重得多，因此：拒答时零正文、引用条号级校验、validity 硬约束永不放宽、入口路由保守判定（宁可多花40秒不可漏答真问题）、地域判断"宁可漏问不可多问"、汇总失败"宁可只报进度也不生成没依据的法律结论"。几乎所有"保守"选择都能追溯到这一条。

**2. 裁决交给代码，不交给模型。** 该不该辩（trigger）、引用可不可核（citations）、置信度几档（converge）、咨询类型（consult_mode）、校验完成度（verify）全是可穷举可复算的纯函数。模型产出只当输入不当结论——"同一条 trace 重放，档位必须一样"。这与对抗辩论的"裁判数据结构里没有胜诉率字段"一脉相承：不给模型越权的可能。

**3. 降级不抛异常，观测不打断业务。** 检索炸了变 degraded、辩论失败变 None、模型不可用走兜底；trace 的 `NULL_SPAN`、日志 filter/formatter、payload 统计全吞异常，`Span.__exit__` 返回 False 不吞业务异常。三重保证监控和降级本身不是故障源。

**4. 隐私与可观测的精细平衡。** 内存保留原文（当轮分析需要）、落盘脱敏（长期留存风险）、正文默认不落盘只记长度、但错误与降级原因照实记——"压成占位符就白记了"。 reversible 脱敏（手机 `138****5678`）保留尾号供手工核对，金额/日期/省市县刻意保留。

**5. 实测驱动，拒绝拍脑袋。** 延迟预算按实测写300s（15s的教训是辩论从未触发）、重排阈值0.50来自平台区标定、Fused Top40来自真实案例被挤出、概念化改写目标端抄法条原文来自排名实测、fail_open 默认来自误拒代价分析。约40个 `probe_*.py` 记录被否决方案的真实数据——"一切实验留痕"。

**6. 把边界写进文档，把错误变成可观测数据。** 数据边界（279指导性案例、1104部已修改、非权威 referee_result）、指标陷阱（恒为0的 fabricated_citations）、已知残留、口径冲突全部写进 README 而非藏在代码里。这是"指标恒为0最危险的地方不是它长得像证据"的延伸——诚实标注不确定性本身就是系统质量的一部分。

**架构 trade-off 小结**：这是一个**单机、单进程、零运维**的桌面工具定位，一切设计（bat 握手、后台预热、端口顺延、磁盘即真相源、关闭窗口即停服）都服务于"用户双击就能用、数据不出机、错了能自查"。它不追求分布式、高并发或在线学习，而把工程复杂度投在了"检索精度"与"输出正确性护栏"这两个法律场景真正的核心上。

---

## 7. 附录：关键参数与数字速查

### 7.1 RAG 检索参数

| 参数 | 值 | 位置 |
|---|---|---|
| 向量模型 | BAAI/bge-small-zh-v1.5（512维，CPU） | hybrid_search.py:52 |
| Query prefix | 为这个句子生成表示以用于检索相关文章： | hybrid_search.py:53 |
| 重排模型 / 阈值 | bge-reranker-base / 0.50 | rerank.py:35,45 |
| RRF k / 单路k / 融合池 / 最小池 | 60 / 30 / 40 / 5 | hybrid_search.py:55-61 |
| 形态权重(BM25/Dense) | article .8/.2, term .6/.4, colloquial .2/.8, mixed .5/.5 | hybrid_search.py:76-81 |
| 时效乘子 | 尚未生效.85 / 被取代.90 / 已修改.92 | hybrid_search.py:83 |
| 位阶boost | 宪法法律.18 / 行政法规.10 / 司法解释监察.08 | hybrid_search.py:84-86 |
| 条号/点名法规乘子 | 融合侧 ×3.0/×1.6，重排侧 ×1.60/×1.15 | hybrid_search.py:576, rerank.py:199 |
| gather 上限 / 上下文预算 | 120000行 / 3000字符 | dense_index.py:213, context.py:41 |
| 切片参数 | 450字 / 60重叠 | LAW_database/README.md |
| 域外判定词距窗口 | 4 | answerability.py:63 |

### 7.2 业务与后端参数

| 参数 | 值 | 位置 |
|---|---|---|
| 主模型 | deepseek-flash（思考型） | config.py:238 |
| LLM_MAX_TOKENS | 6144（截断自动翻倍至上限8192） | config.py:71, llm.py:240 |
| 安全判定 | 8句批 / LRU4096 / 置信度<0.55的block降review | judge.py |
| DOMAIN_THRESHOLD | 0.75 | config.py:99 |
| 上下文保留 | 最近5轮完整 / 摘要预算1200字符 / 单段500 | config.py:113-115 |
| 辩论触发 | 命中≥2 / 剩余token≥6000 / 剩余时间≥50s | config.py:135,138,167 |
| 辩论温度 | 正方0.3 / 反方0.1 / 裁判0.1 | config.py:139-141 |
| verify模式 | auto（规则先行，未完成才复核） | config.py:184 |
| 任务并发 / 延迟预算 | 3 / 300000ms(软目标) | config.py:187,164 |
| 脱敏开关 / trace正文 | LCA_REDACT=1 / LCA_TRACE_TEXT=0 | redact.py, trace.py |
| 留存天数 | trace14 / memory90 / sessions14 | retention.py:49-51 |
| Web监听 / 端口探测 | 127.0.0.1:8765 / 顺延12个 | web_app.py:707,687 |
| 前端 text 上限 | 20000字 | web_app.py:554 |

### 7.3 测试与评测基线

| 项目 | 数量/结果 |
|---|---|
| 业务逻辑离线测试 | 345 项全绿（LCA_OFFLINE=1，零费用） |
| 辩论 golden set | 63 条（33触发+30不触发），规则层100% |
| MCP 离线测试 | 39 项全绿 |
| 检索模块测试 | 29 项全绿 |
| RAG 30题评测 | 融合池30/30、Top5 26/30(87%)、端到端5.6s |
| 重排标定 | AUC 0.7042，池内有真答案时纯分数Top5=100% |

### 7.4 本次分析发现的一处文档不一致

`orchestration/README.md:235` 标注 `LCA_LATENCY_BUDGET_MS` 默认 15000，但 `lca_core/config.py:164` 实际默认 `300000`，根 README 也明确 300s。**以 config.py 为准**（早期 15s 的教训见 §4.4）。

另：本报告分析期间已修复一处实际缺陷——`retrieval/engine.py` 的 `DEFAULT_RAG_DIR` 原按旧桌面布局拼 `parents[2]/"LCA"/"LAW_RAG"`，迁移到 `D:/LCA` 后会算成 `D:/LCA/LCA/LAW_RAG`（不存在）导致检索降级；已改为 `parents[2]/"LAW_RAG"` 并实测验证检索恢复（真实检索召回5条全国级法条，`degraded=False`）。

---

*报告完 —— 2026-11-22*
