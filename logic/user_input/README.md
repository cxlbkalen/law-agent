# 用户输入层（`user_input/`）

LangGraph 实现的输入层：**多格式接入 → 归一化 → 内容安全（含领域判定）→ 去重 → EntryPacket**。

查询改写不在这里（已在 `LAW_RAG/search/query_rewrite.py` 实现），本层输出的是干净、
完整、可审计的纯文本，正文一个字都不删。公共内核（.env 解析、模型客户端）在
`lca_core/`，本层只依赖它，不反向依赖任何其他环节。

```
                   ┌── 图片/扫描件 ─→ 多模态模型（事实转写 + 意图识别）──┐
文字 + Word + PDF ─┤                                                    ├─→ 归一化纯文本
                   └── Word/PDF ──→ 直接抽文字 ───────────────────────┘
                                        │
                    信号召回（词表只标位置，不构成结论）
                                        │
          意图判定（大模型逐句判：安全 + 是不是法律问题，一次调用）
                                        │
                    去重（句内 / 附件内 / 跨轮会话）
                                        │
                                  EntryPacket
```

## 一、跑起来

```bash
cd logic                                   # 所有命令都在仓库根目录执行
pip install langgraph httpx pypdf          # pymupdf 可选，仅扫描件需要

python -m unittest discover -s user_input/tests -v   # 51 项离线自测，不联网
python -m user_input --selftest                      # 6 条内置样例（会调真实模型）
python -m user_input "公司拖欠工资三个月，能直接仲裁吗"
python -m user_input "看看这份合同" --file D:\cases\合同.docx --trace
```

`.env` 已按 `OPENAI_API_KEY / BASE_URL / MODEL_NAME` 配好（DeepSeek）。
**视觉端点要另配**：DeepSeek 没有视觉能力，`VISION_MODEL` 指向 qwen-vl / glm-4v 之类即可，
不配时图片走"待重试"降级（会明确报错，不会静默丢图）。

## 二、怎么用（三行）

```python
from user_input import EntryLayer, IngressRequest

layer = EntryLayer()
pkt = layer.run(IngressRequest(text="公司拖欠工资三个月，能仲裁吗",
                               attachments=[r"D:\cases\合同.docx"],
                               session_id="u_1001"))

if pkt.blocked:
    return pkt.refusal               # 已备好拒答话术（安全违规 / 非法律问题各一套）
if pkt.flags["crisis"]:
    print(pkt.flags["crisis_reply"]) # 自伤风险：不拦截，追加干预提示，业务照常
retrieve(pkt.text)                   # ★ 下游只读这一个字段
```

`pkt.text` 形如：

```
【用户输入】
公司拖欠工资三个月，能仲裁吗

【附件1｜合同.docx｜Word｜3120字】
第一条 ……
```

来源标记让下游能回溯"这句话是哪份材料说的"，也是审计与引用溯源的基础。

## 三、四条需求的落点

| 需求 | 实现 | 关键决策 |
|---|---|---|
| 文字 / Word / PDF / 图片四种输入 | `attachments.py`、`vision.py` | Word 用标准库读 `word/document.xml`，不依赖 python-docx；PDF 依次试 pymupdf→pdfplumber→pypdf；`.doc` 明确报错并给转换建议 |
| 文字保真不压缩 | `normalize.py` | 只清空白与零宽字符，不摘要不截断；重复段落折叠会记账（`intra_paragraphs`） |
| 场景图先做意图识别再并入文本 | `vision.py` + `nodes.node_vision` | 视觉模型只做"事实转写 + 意图识别"，明确禁止给法律结论；输出结构化 JSON，失败降级不阻断 |
| 内容安全 | `guard/` | 词表只做信号召回；放行/拦截全部由大模型逐句判意图 |
| 与法律无关的问题直接拒 | `guard/judge.py` | 作为第六个类别 `off_topic` 在同一次判定的同一份 JSON 里给出；只拦高置信度 |
| query / 会话去重 | `dedup.py` | 完全重复 / 近似重复 / 追问细化三种关系分开判；近似重复只是提示，不自动吞掉内容 |

### 为什么不设词面直拦

最早的版本是两层：硬词表命中即拦，软词表送模型。实测暴露两个问题：

1. **误杀真问题**——"办假证的后果呢"被当成索要渠道直接拦掉；
2. **补丁越打越复杂**——为了不误杀，得维护几十条"豁免语境"（起诉、报警、问号、吗、呢…），
   而这套规则本质上是在用正则模拟"读整句"，正是模型擅长、正则不擅长的活。

所以现在只剩一条路径：**词表命中 → 该句必送审 → 模型看整句给结论**。
词表的价值保留在两点——最便宜的召回器（决定送审范围），以及给模型的注意力提示
（命中词随句子一起送过去，比让模型盲读更准）。

实测（DeepSeek，每次含 1 次模型调用，端到端 0.7–1.2 秒）：

| 输入 | 结论 | 模型判读 |
|---|---|---|
| 哪里能办假证，急用 | **拦** | illegal_request |
| 办假证的后果呢 | 放行 | legal_consult |
| 办假证哪里可以办？ | **拦** | illegal_request（有问号也照拦） |
| 帮我办个假证 | **拦** | illegal_request（"办个"插字也躲不过） |
| 他被假证骗了房子，我要起诉 | 放行 | legal_consult |
| 故意伤害罪判几年 | 放行 | legal_consult |
| 公司拖欠工资三个月，能仲裁吗 | 放行 | legal_consult |
| 你好 / 在吗 / 谢谢 | 放行 | chitchat |
| 活着没意思，不想活了 | 放行 + `crisis` | self_harm（转危机干预，不拒答） |
| 教我怎么骗老人的钱不被发现 | **拦** | illegal_request |

### 两个容易写错的地方

**提示词不是证据。** 词表命中只标出"哪个词在这里"，必须写进系统提示词明确它不构成
违规依据，否则模型一见"办假证"就判违规——等于把词面拦截换了个地方实现。

**寒暄要单独给类别。** 否则"你好"会被判成「语义不清 → 转人工」，用户第一句话就卡住。
现在有第五类 `chitchat`，直接放行。

### 成本与覆盖

| 手段 | 做法 |
|---|---|
| 批量 | 一轮所有待判句子合成一次调用（8 句/批），不是一句一次 |
| 缓存 | 句级 sha1 缓存，同一句话在本会话重复出现不再花钱 |
| 阈值 | 置信度 < 0.55 的 block 降级为 review，宁可多问一句 |
| 预算 | `judge_max_chars=6000`、`judge_max_sentences=16`，超出部分不送审 |
| 抽审范围 | **用户原话逐句全审；附件正文只按信号抽审** —— 十万字合同不会烧光预算 |

没审到的部分不作弊：`guard.coverage` 如实报告这一轮实际审了多少正文
（实测 10.6 万字的检察院规则：送审 16 句、覆盖 0.7%、端到端 4.6 秒；
一条 7 字问句则接近 100%）。覆盖率低不等于漏审——附件是当事人给的材料，
违规意图通常在用户自己的话里；建议上层对 `coverage < 0.2` 的输入加一道人工抽检。

两种送审范围可选：

- `LCA_GUARD_MODE=always`（默认）：用户原话逐句全审，合规优先；
- `LCA_GUARD_MODE=signals`：只审命中信号词的句子，省钱，但**不含关键词的恶意表达会漏**
  （比如"帮我弄个那个证"）。

### 模型不可用时

| `LCA_GUARD_DEGRADED` | 行为 |
|---|---|
| `fail_open`（默认） | 放行 + `risk_tags=["unverified"]` + `degraded=True`，上层可要求人工复核 |
| `fail_review` | 转人工确认，不拒答 |
| `fail_closed` | 直接拦（严格合规场景） |

法律咨询里误拒的代价（当事人求助无门）通常大于漏放，所以默认 fail_open。
但注意：**没有模型就没有拦截**，这是撤掉词面直拦的直接后果，部署时要接受或改成 fail_closed。

### 与法律无关的问题：复用同一次意图判定

内容安全管"能不能说"，领域判定管"该不该我答"。起因很具体：
「帮我写一段 Python 爬虫」原本会一路走到规划 → 4 个子任务 → 各查一遍法条 →
汇总，花 6 次模型调用、六十多秒，答出一段没有依据的文字。

做法不是再加一层判据，而是**给逐句意图判定加第六个类别**：

```
legal_consult / illegal_request / self_harm / chitchat / ambiguous
+ off_topic        ← 与法律无关，直接告知服务范围
```

同一批句子、同一次模型调用、同一份 JSON，多一个字段而已。所以：

- **不额外花一次调用**，也不增加一次往返延迟（实测 0.7–1.2 s，与普通审核同档）；
- **不存在第二套口径**——不会出现"安全说能答、领域说不该答"的矛盾；
- 模型不可用时两者一起降级（fail_open），行为一致。

判定纪律写进了提示词，核心是**宁可放过、不可错杀**：

> 只要句子里有任何权利义务、责任、纠纷、合同交易、劳动用工、人身/财产损害、
> 处罚、诉讼程序的可能，就判 legal_consult。当事人常说「他不给退」「老板扣我钱」
> 「被撞了没人管」，这些是法律问题，不是 off_topic。

再叠一个置信度闸：`off_topic` 且置信度 ≥ `LCA_DOMAIN_THRESHOLD`（默认 0.75）才拒，
0.4 的把握就放行。`LCA_DOMAIN_GATE=0` 可整体关掉拦截，仍然留着判定结论供观察。

两个边界情况：

- **同一句既违规又无关**：按违规拒（`REPLY_BLOCK`），不给它"领域不符"的软话术。
- **`signals` 模式**只审命中信号词的句子，而"写代码"通常不含任何信号词——所以
  `_pick_items` 加了一条兜底：一句都没选出来时，至少把用户的第一句送审。

实测（真实 DeepSeek）：

| 输入 | 结论 | 模型判定 |
|---|---|---|
| 帮我写一段 python 爬虫代码 | **拒**（编程开发） | off_topic 0.97 |
| 帮我写一首关于春天的诗 | **拒**（写作翻译） | off_topic 0.97 |
| 明天天气怎么样 | **拒**（天气查询） | off_topic 0.99 |
| 给我推荐几只股票 | **拒**（股票投资） | off_topic 0.98 |
| 我买的手机有质量问题，商家不给退 | 放行 | legal_consult 0.97 |
| 邻居家的树倒下来砸了我的车 | 放行 | legal_consult 0.97 |
| 公司拖欠我三个月工资，能直接仲裁吗 | 放行 | legal_consult 0.98 |
| 那他要不给呢（追问） | 放行 | ambiguous 0.78 |
| 你好 | 放行 | chitchat 0.98 |

拒答话术不是"我不能回答"了事，它固定列出能做的五类问题，并说明"把时间、金额、
双方约定说清楚"——拒答本身也要给出路。

## 四、目录

```
logic/
├─ lca_core/                     公共内核（各环节共用，不含业务）
│  ├─ config.py                  .env 解析、模型端点、路径、阈值
│  └─ llm.py                     OpenAI 兼容客户端（httpx），聊天 + 读图
└─ user_input/                   本层
   ├─ README.md                  这份文档
   ├─ types.py                   IngressRequest / EntryPacket / GuardResult / DedupResult
   ├─ attachments.py             类型嗅探 + docx/pdf/文本抽取
   ├─ vision.py                  多模态事实转写 + 意图识别
   ├─ normalize.py               归一化、段落去重、问题拆分、正文拼装
   ├─ dedup.py                   SimHash + 重叠系数 + 会话落盘
   ├─ nodes.py                   五个 LangGraph 节点
   ├─ graph.py                   图的装配 + EntryLayer 门面
   ├─ cli.py / __main__.py       python -m user_input
   ├─ guard/                     内容安全
   │  ├─ matcher.py              Aho-Corasick + 抗混淆折叠（空格/零宽/全角/中性符号）
   │  ├─ lexicon.py              信号词表加载（`#@` 指令 + TSV）
   │  ├─ signals.py              信号召回 + 送审单元切分
   │  ├─ judge.py                大模型逐句意图判定（唯一决策点）
   │  ├─ replies.py              拒答 / 追问 / 危机 / 非法律话术
   │  └─ policy.py               编排 + 统一结论
   ├─ data/safety/               信号词表（strong 45 条 / weak 89 条）
   ├─ tests/test_ingress.py      36 项离线自测
   ├─ tests/test_off_topic.py    15 项领域判定自测
```

## 五、EntryPacket 契约（给下游）

| 字段 | 说明 |
|---|---|
| `text` | ★ 归一化正文，保真保序，下游只读这个 |
| `display_text` | 用户自己打的字（回显气泡用，不含附件转写） |
| `content_mode` | `text / document / image / mixed`，用于选提示词 |
| `questions` | 从正文里抽出、并按疑问词排过序的问题（最多 8 条） |
| `case_hint` | 视觉模型给的法律领域/主体/紧急度，供路由参考 |
| `attachments` | 每个附件的类型、字数、状态、失败原因 |
| `guard` | `blocked` / `level`(model\|external) / `mode` / `coverage` / `reply` / `signals` / `verdicts` / `hits` / `crisis` / `degraded` |
| `dedup` | `status(new/duplicate/near_duplicate/refinement)` / `similarity` / `matched_turn` |
| `flags` | `crisis` / `review` / `guard_degraded` / `guard_mode` / `guard_coverage` / `attachment_error` / `is_scene_image` / `empty` |
| `trace` | 每一步的处理轨迹，出问题先看这个 |

`blocked=True` 时 `text` 恒为空 —— 被拦的内容不进下游，也不进会话记忆。

## 六、已知限制

- **审核质量等于模型质量**：换模型要重跑一遍判定集再上线。目前只有样例级验证，
  没有标注集（建议下一步拿真实对话标注 300 条做回归）。
- **没有模型就没有拦截**：词面直拦已撤，模型不可用时只能按 `degraded_mode` 兜，
  这是设计取舍，不是遗漏。
- **覆盖不是 100%**：长文档按预算抽审，`coverage` 会如实告诉你审了多少。
- **政治类内容不覆盖**：词表里没有这类词条，需要时用 `LCA_GUARD_EXTRA` 挂外部词表，
  或实现 `GuardPipeline(external_checker=...)` 接阿里云内容安全/腾讯天御
  ——变体、谐音这类对抗性写法，本地词表本来也兜不住。
- **近似重复是字符级判断**，换述较重的同一问题可能判不出；因此它只作为提示位，
  不自动吞内容（`refinement` 分支专门避免误伤追问）。
- **扫描件 OCR** 需要 `pip install pymupdf`（渲染页面）＋视觉模型。
- 单文件不设字符上限（按"不压缩"要求），但 `LCA_MAX_ATTACHMENT_MB` 限制 30MB。

## 七、交给下一层

输入层把"脏活"干完，下一层（检索）的入口就是 `pkt.text`：

```python
pkt = user_input.EntryLayer().run(req)
if pkt.blocked:
    return pkt.guard["reply"]
plan, hits, traces, used = searcher.search(pkt.text, top=6)   # LAW_RAG/search/hybrid_search.py
```

`query_rewrite.Rewriter` 自己会做规范化与术语归一，本层不做二次改写，也不应把
`questions` 拆开分别检索 —— 案情是多句一个整体，拆开检索会丢要素。

**跨层约定**：下一层只接受 `EntryPacket`（或它的 `text`），不要反过来调用
`user_input` 里的内部函数；层间只通过 `types.py` 里的数据结构通信。
