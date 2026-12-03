# DESIGN.md — 法律咨询 Agent 比赛答辩 PPT

## 全局视觉约定（一次定好，全篇不换）

### ① 画布与安全区
- 画布 1280×720；页面 padding：上下 60 / 左右 64
- 页眉 y 0–92（深蓝顶条 + 页面主标）；内容区 y 104–650；页脚 y 670
- 内容区宽 1160（x 60–1220），高约 546

### ② 配色（学术风 · 蓝白克制）
- 主色 宝蓝 `#1E4FA8`（顶条/编号/强调）；藏蓝 `#0E3F8C`（章节/深底）
- 辅色 中蓝 `#3D7BD9`；浅蓝 `#E8EFF8` / `#F0F5FC`（卡底）；描边 `#D6DCE5`
- 强调 警示红 `#D9534F`、数据黄 `#FFC107`（各页 ≤3%）
- 底色 `#FFFFFF` / `#F7F9FC`；正文 `#1A2230` / 副 `#4A5568` / 辅 `#8B97A8`
- 面积纪律：蓝族 35–55%，白 30–55%，红黄合计 ≤5%，无金色

### ③ 字体系统
- 中文：思源黑（默认无衬线）；西文长标题：Times/衬线
- 封面主标 60–72；章节大字 96–120；巨型数据 72–108
- 页面主标 32–36；卡内小标 24–26；正文 20–24；注解/页脚 14–16
- 同页 ≤4 种字号；相邻层级差 ≥4px

### ④ 视觉母题
- 深蓝顶条左端一枚「§ 编号 + 细竖线」，全篇固定；页脚左下「智能宇宙 · 厦门大学人工智能挑战赛」，右下页码
- 每页主标下 1px 贯通细线（仅主标一处，不下放到卡片）

### ⑤ 配图清单
- 全篇 L1 统一为「流程/架构 SVG 线稿」（内联 <svg>，证据型），不用照片/3D/卡通
- 无外部图片；图标统一 FAIcon 实心、同尺寸

## 逐页设计

### P1 封面 · cover · hero/peak
- 居中论文式：中文主标「法律咨询 Agent」、英文副题「A High-Trust Vertical Legal Consultation Agent」、
  赛事「第六届厦门大学人工智能挑战赛」、队伍「智能宇宙」、队长石智宇 / 队员刘沐宇、日期 2026-10-30
- 深蓝顶条 + 底部信息条；visual: 右侧抽象「法条×检索」SVG 线稿；留白 ~35%
- anti_pattern: 禁红金、禁人物照、禁烟花装饰

### P2 目录 · catalog · supporting/valley
- 左深蓝栏「CONTENTS」，右 4 组条目：① 问题与定位 ② 技术方案 ③ 可信机制与 Agent 体系 ④ 实测成效与安全
- visual: 编号方块 + 胶囊导航；density 约 60 字
- anti_pattern: 禁圆球编号、禁英文比中文抢眼

### P3 问题与机遇 · content · supporting/valley
- 主标「法律服务供需失衡，通用 AI 又不敢用」；三卡：供需失衡（83万律师集中头部）/ 信任危机（幻觉捏造法条）/ 技术红利（官方库+BGE+Rerank）
- 底部结论条：需要一个「高可信、有边界」的垂直 Agent
- visual: 三张淡描边卡 + FAIcon；density 约 260 字
- anti_pattern: 禁多张深蓝实色卡；禁对称罗列三大优势的空标题

### P4 产品定位与目标人群 · content · supporting/valley
- 主标「定位：AI 法律初诊分诊台 + 维权流程导航仪」；左「不做/做」对照，右三类人群（C端/B端/基层法律工作者）
- 金句条：「AI 自动化处理 + 真人律师兜底」
- visual: 双栏对照 + 人群卡；density 约 250 字
- anti_pattern: 禁 50:50 等分双栏（用 4:6）

### P5 四大应用场景 · content · supporting/valley
- 主标「聚焦高频小额、有出处、可兜底的场景」；三卡横排：小额纠纷初诊 / 证据清单 / 合同风险初筛（不做标准化文书生成）
- 每格含场景+Agent动作；底部结论
- visual: 2×2 卡矩阵 + FAIcon；density 约 240 字
- anti_pattern: 禁四张等宽卡片无连接（加共享外框+编号）

### P6 核心方案总览 · content · hero/peak（转场式技术架构）
- 主标「可信机制前置的四层架构」；一张 SVG 分层架构图：用户输入层→检索层→编排层→后端基座，右侧标注「裁决交给代码」
- visual: L1 架构 SVG 占 C 区 60%；density 约 140 字
- anti_pattern: 禁把架构画成等宽卡片堆；禁文字压图看不清

### P7 RAG 数据底座 · content · supporting/valley
- 主标「三库分离：正文 / 向量 / 全文各自演进」；三卡（law.db 785MB / vecs.npy 927MB / law_fts.db 1.03GB）+ 规模数字（29318 法规 / 452835 切片 / 512维）
- 底部结论：chunk_id 单一主键，重嵌不动关系库
- visual: 三联 KPI + 三库卡；density 约 230 字
- anti_pattern: 禁巨型数字与解读同行

### P8 检索全链路 · content · supporting/valley
- 主标「八阶段检索：从大白话到可引用法条」；SVG 横向流程图：地域判断→查询改写→元数据过滤→六路召回→RRF融合→条级重排→上下文→可答性
- visual: L1 流程 SVG 占主区；density 约 180 字
- anti_pattern: 禁节点超过可读密度；禁用 Kroki

### P9 可信机制 · content · supporting/valley
- 主标「无出处不回答：三道引用闸 + 条级校验」；左：条级重排解决切片稀释（0.5249→0.7213）；右：出口终检条号级映射、域外零正文拒答
- 金句：「只换引用，不删句子」
- visual: 双卡对照 + 数据锚点；density 约 240 字
- anti_pattern: 禁红黄超标；禁把护栏写成营销话术

### P10 用户输入层与记忆上下文 · content · supporting/valley
- 主标「入口把好关，上下文不丢事实」；上：输入层四步（接入→归一化→安全→去重）+ 一次调用判6类；下：滚动摘要+完整回放+系统提示词钉死首位
- visual: 流程条 + 双卡；density 约 250 字
- anti_pattern: 禁把词表写成拦截器（要写召回器）

### P11 Agent 范式 · content · supporting/valley
- 主标「Plan-Execute 主干 + 对抗辩论分支」；SVG：入口五路（fast/strong/solo/plan/reject）→规划→执行→校验→[争议类]辩论→汇总
- 辩论五条件与三道闸作标注；visual: L1 流程 SVG；density 约 200 字
- anti_pattern: 禁架构图与 P6 雷同（本页强调分支与路由）

### P12 后端基座 · content · supporting/valley
- 主标「全链路可观测的单机服务」；三卡：trace span 树（trace_id/turn_id/session_id 贯穿）/ 结构化日志（脱敏+轮转+互查）/ FastAPI（SSE 两段式+会话管理）
- visual: 三联卡 + FAIcon；density 约 250 字
- anti_pattern: 禁把三个系统写成等宽无差别卡

### P13 实测成效 · content · hero/peak（数据冲击页）
- 主标「实测：召回与可信均达可用水平」；KPI 巨数：融合池 30/30（100%）、Top5 26/30（87%）、端到端 5.6s；柱状图对比 单路 vs 融合
- 关键判断：召回不是瓶颈，护栏未因提速而放松
- visual: 巨型数字 + 柱状图；density 约 180 字
- anti_pattern: 禁等宽卡片横排；禁核心数字塞进图角落

### P14 合规安全与工程哲学 · content · supporting/valley
- 主标「把边界写进系统，而不是藏在文档里」；左：合规（算法备案/免责声明/数据脱敏）；右：六条工程哲学浓缩（错误成本优先/裁决交给代码/降级不抛异常/实测驱动等）
- visual: 双栏 + 编号标签；density 约 260 字
- anti_pattern: 禁形容词堆砌卖点标题

### P15 致谢 · ending · hero/peak
（原 P15「团队与开发计划」已应用户要求删除；原 P16 致谢顺延为 P15。）
- 居中「谢谢」+ 项目名 + 队伍 + 赛事；深蓝顶条延续封面
- visual: 简洁线条 + 项目标语；留白 ~40%
- anti_pattern: 禁烟花金饰印章；禁堆正文
