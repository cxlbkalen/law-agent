# 环节 3｜检索（retrieval）

把同级 `../LAW_RAG` 那套混合检索包成上游可以直接吃的形状。
**不重写检索算法**——BM25 + 稠密双路召回 → 动态 RRF → 重排已经在那套里做完了。
这一层做四件：查询增强、元数据过滤、路径适配、结果归一与降级。

```
query ──► query_enhance（规则，零成本）──► LawRAGEngine（带 Filters）──► HybridSearcher ──► Hit[]
              │                                │
              └─ 主题补实体/地域收敛             └─ 缺依赖 → degraded（不抛异常）
```

## 查询增强（query_enhance.py）

LAW_RAG 自己的 Rewriter 覆盖不到的两个缺口，在这里用规则补：

1. **词条不命中**：词表里有「被人打了 → 人身损害 侵权 赔偿」，但用户说
   「被别人打伤了，鼻子流血」字面匹配不上，归一空转，只剩身体部位词「鼻子」
   走 BM25，把检索带偏。这里按主题补上法名与争点词（治安管理处罚法、
   民法典侵权责任编、伤情鉴定……）。
2. **地域不收敛**：地方法规占语料 90.5%（26550/29293），用户没提地名时
   `Filters.regions=[]` 在 LAW_RAG 里是"不过滤"，`auto_relax` 命不够又放宽地域，
   家暴条例（含"出警/伤情鉴定/就医"，字面高度重合）就挤掉国家法。

地域是**全局规则**，不是主题例外：

- 用户**没点名地区** → 只检索全国性法律（category 白名单挡住 26550 部地方法规）。
  不管问的是伤情、合同、婚姻、知识产权，一律如此。
- 用户**点名地区**（保定/深圳…）→ 两路检索合并：全国法保底 + 该地区法规，
  地方法规保底占 1/3 席位，避免被全国法的高分挤光。
- 家暴场景**不再特殊对待**：没说地区就查《反家庭暴力法》（全国法），
  地方条例只在点名地区时进池。

实测：无地区时合同/离婚/专利三类问题全部 0 地方法规；点名保定后 4 条国家法 + 2 条保定法规。

开关：`LCA_QUERY_ENHANCE=0` 关闭，用于 A/B 对照。`Retriever.last_plan` 记录
最近一次增强计划（theme/region/expanded/notes），排障时可读。

## 向量库标量倒排（LAW_RAG sidecar）

BM25 侧的 `UNINDEXED` 元数据列是 SQL `WHERE` 前置过滤，**不是**标量倒排。
向量侧后来单独加了一份 sidecar 倒排索引，文件在 LAW_RAG 下：

```
LAW_RAG/search/meta_index.py
LAW_RAG/LAW_database/vec_meta_postings.npz    # field=value → 行号数组
LAW_RAG/LAW_database/vec_meta_postings.json   # 映射 + 指纹
```

- `validity / category / region / year` 都编成 posting list；
- 行号与 `vecs.ids.json` / `vecs.fp32.npy` 严格对齐；
- 指纹覆盖 `law.db + vecs.ids.json + vecs.fp32.npy`，任一变化自动重建；
- 用户说“保定”时，市级法规从标题 token 命中，省级从 `region` 字段命中；
- 全国法单独建 `region=全国`，地域 token 只给地方法规建，避免全国法标题带地名时串味。

`Filters` 先编译成候选行号（交集/并集都在倒排层做完），再交给
`VectorIndex.search(rows=...)` 只在候选行上算点积。实测同一 Filters 下：

```text
全国法候选 24,963 行；旧 mask 路径 1313.6ms；倒排 rows 路径 13.0ms
Top30 chunk_id 完全一致
```

这个 100x 是把旧 `mask_for()` 的 SQL 构造也计入基线的结果；稳态收益主要来自
“只算 2.5 万行而不是 45 万行”。重建命令：

```bash
python ../LAW_RAG/search/meta_index.py --force
```

服务启动预热里会调用 `warm_meta()`，首次构建约 3 秒，加载约 40ms，不会让
第一个用户请求承担这笔开销。

## 三个概念别混

| 状态 | 含义 | 上层该怎么处理 |
|---|---|---|
| `skipped=True` | **我故意不检索**（这个子任务不需要法条） | 正常继续，不要提示"检索失败" |
| `degraded=True` | 引擎坏了/缺依赖 | 打标记，让模型在"无法条依据"下如实作答 |
| `hits=[]` | 检索成功但没有命中 | 按系统提示要求，明说"未检索到"，禁止编法条 |

把"跳过"和"降级"混成一个布尔值，是这类系统最常见的坑：用户会看到
"检索不可用"的提示，而其实只是那个任务本来就不该检索。

## 用法

```python
from retrieval import Retriever

r = Retriever()
res = r.search("公司拖欠工资三个月能仲裁吗")      # 需要法条
res.to_text()                                    # → agent_context 的 rag_text

res = r.search("帮我梳理一下时间线", need=False)    # 不需要法条 → skipped，不碰引擎
```

渲染出来长这样（出处在前，正文在后，模型最容易照着引用）：

```
【法条1】《中华人民共和国劳动法》第五十条｜法律｜2018-12-29｜有效
工资应当以货币形式按月支付给劳动者本人。不得克扣或者无故拖欠劳动者的工资。

【法条2】《中华人民共和国劳动争议调解仲裁法》第二十七条｜法律｜2007-12-29｜有效
劳动争议申请仲裁的时效期间为一年……
```

## 降级与依赖

真实检索要 `chromadb + sentence_transformers + torch + jieba`，外加 900MB 向量索引。
**冷启动约 40 秒**（加载 45 万 × 512 向量），之后同一进程内热查询约 10 秒/次——
所以编排层对同一 query 做缓存，重试轮不会重复付这个代价。

默认解释器里没这些时：

```json
{"available": false, "reason": "缺少依赖：chromadb、sentence_transformers、torch、jieba"}
```

此时 `search()` 返回 `degraded=True` 而不是抛异常——**检索挂了也要能出答案**，
只是答案里必须如实说"没有检索到法条依据"。

装了依赖的解释器（本机是 `python`）可以直接跑：

```bash
python -m retrieval "劳动合同到期不续签需要赔偿吗" --text
```

## 强实体旁路（精确条文）

输入形如 `《民法典》第五百七十七条` 时，`parse_strong_article()` 会识别法名和条号，
`Retriever.exact_lookup()` 直接走 SQLite：

```text
documents.title = ? AND chunks.first_no <= ? AND chunks.last_no >= ?
```

这条路径**不加载向量、不跑 BM25、不跑 Rerank、不调用 planner**。
编排层在 `intake` 之后直接路由到 `strong` 节点，只保留一次短答复生成。
精确失败时自动回退完整链路，不会把"没查到"伪装成答案。

## 历史时间路由

`detect_time_scope()` 识别 `2015 年 / 当时 / 旧法 / 已废止` 等表达。
命中历史口径时：

- `validity` 从 `有效` 放宽为含已废止；
- 仍然排除 `尚未生效`；
- 查询扩展补入 `当时有效法律 / 法不溯及既往 / 物权法` 等线索；
- synthesize 最前面注入时间口径硬约束，禁止用现行法倒套过去。

## 缓存

同一 query 在重试轮里会被反复请求（plan-and-execute 第 2、3 轮会重跑未完成任务），
所以按 `(query, top, historical)` 做了进程内 FIFO 缓存。**降级结果不缓存**：下次可能就好了。

同时首次检索或预热会幂等创建 B-Tree 索引：`documents(validity/title/region)`、
`chunks(first_no, last_no)`；不改语料、不动 embedding。

## 目录

```
retrieval/
├─ types.py      Hit / RetrievalResult / to_text / merge_results
├─ engine.py     LawRAGEngine（LAW_RAG 适配 + 降级）、NullEngine
├─ retriever.py  门面：need 开关、缓存、合并、统计
├─ cli.py        python -m retrieval
└─ tests/        22 项，全部离线（假引擎，不加载向量库）
```

## 配置

| 变量 | 默认 | 含义 |
|---|---|---|
| `LCA_RAG_DIR` | 同级 `../LAW_RAG`（代码按 `__file__` 推导） | LAW_RAG 根目录 |
| `LCA_RAG_TOP` | `5` | 每次检索返回条数 |
| `LCA_RAG_ENABLED` | `1` | 置 0 用 `NullEngine`，完全不检索 |

## 已知边界

- 检索质量（recall@k、条号命中率）由 LAW_RAG 自己的 `eval_*.py` 负责，这一层不做评测；
- 不做跨语言、不做网络检索，只查本地现行有效的法律库；
- `validity=有效` 是默认硬约束；只有识别到历史时点才临时放行已废止法，并排除尚未生效；
- 强实体旁路只认「法名 + 条号」，裸条号不走旁路，避免不同法律条号撞车。
