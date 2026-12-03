# -*- coding: utf-8 -*-
"""交叉编码器重排（BGE-reranker-large）。

为什么召回和重排要用两种模型：
  - bi-encoder（bge-small）：query 和 doc 各自独立编码成向量再算余弦。doc 的向量可以
    离线算好建索引，所以能扫百万级候选；但两段文本从没"见过面"，"不满两周岁的子女"
    和"两周内提出异议"在向量空间里可能挨得很近。
  - cross-encoder（bge-reranker）：把 [query, passage] 拼成一条序列送进 Transformer，
    注意力直接在 query 词和 passage 词之间流动，能判出"这个'两周岁'是不是在说抚养"。
    代价是每对候选都要单独跑一次前向，没法预建索引，只能对几十条做。

所以分工固定为：BM25 + Dense 双路召回 → RRF 融合出 Top30 → cross-encoder 精排 → Top5。

用法:
  python rerank.py "没满2岁宝宝归谁"
  python rerank.py "没满2岁宝宝归谁" --top 5 --pool 30 --threshold 0.50
  python rerank.py --probe          # 看分数分布，用来校准阈值
  python rerank.py "..." --device cuda   # 有显卡时
"""
import argparse
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from hybrid_search import Filters          # noqa: E402

# 默认 base：30 题严格 A/B 下 Top5 26/30（large 25/30）、Top1 15/30（large 16/30），
# 重排延迟 5.0s vs 17.5s（3.5 倍）。要切回 large 用
#   Reranker(model_path="BAAI/bge-reranker-large")
# 或 eval_chain.py --model BAAI/bge-reranker-large --threshold 0.55。
MODEL = "BAAI/bge-reranker-base"

# 阈值跟着模型走：base 的分数整体偏低（均值 0.329 vs large 0.373），沿用 0.55
# 会把民法典 282 那条（base 打分 <0.55）整条枪掉。base @0.50/0.45 都是 26/30，
# @0.55 只有 25/30；0.45–0.50 是平台区不是尖峰，取 0.50 更保守。
# 条目级打分（granularity="article"）是阈值能压低的前提：
#   - 整块切片打分时，《民法典》第一千零八十条至第一千零八十四条（1084 是切片的真答案，
#     埋在同块末尾）只有 0.5249；
#   - 按条拆开单独打分后，1084 条自己拿到 0.7213，稳稳过线。
# 阈值在这里只当守门员，不承担排序职责——这正是一个相关性阈值该有的样子。
THRESHOLD = 0.50
POOL = 40      # RRF 输出送重排的候选数（与 hybrid_search.FUSED_TOP 一致）
TOP_N = 5      # 重排后输出的条数


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# 「第X条」标记。中文数字含 〇/零/两，法条里"第二百八十二条"这类最多到四位。
_ART_RE = re.compile(r"第[一二三四五六七八九十百千零〇两]{1,8}条")
# 一条法条正文短于这么多字就不单独成段（"第一百二十条 本法自2021年1月1日起施行。"）
_MIN_SEG = 12
# 排除"引用型"条号。司法解释和法条正文里大量出现"依据民法典第一百七十二条""符合刑法
# 第二百六十四条"这类交叉引用，若当成自己的条文边界，会把切片切成半句话，还会把别的法
# 的条号标成自己的命中条——法律场景里错的出处比没有出处更糟。
_REF_TAIL = ("民法典", "刑法", "刑诉法", "民诉法", "法", "典", "条例", "规定",
             "解释", "办法", "细则", "通则", "合同", "决定")


def split_articles(text, max_segs=12):
    """把整块切片按「第X条」拆成 [(条号, 正文), ...]，拆不开就返回空。

    只做纯文本切分，不改库。切片本身跨几条法条是 450/60 切法的既定事实，
    重排阶段按条拆开喂模型，比回炉重切片再重编码（14 小时）划算得多。
    """
    if not text:
        return []
    marks = []
    for m in _ART_RE.finditer(text):
        tail = text[max(0, m.start() - 6):m.start()]
        if tail.endswith(_REF_TAIL):     # "……民法典第一百七十二条"，是引用不是本条
            continue
        marks.append(m)
    if len(marks) < 2:          # 只有一条或没有条号，整块就是一条，拆了没意义
        return []
    segs = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = text[m.end():end].strip()
        if len(body) < _MIN_SEG:
            continue
        segs.append((m.group(), body))
        if len(segs) >= max_segs:
            break
    return segs if len(segs) >= 2 else []


class Reranker:
    def __init__(self, model_path=MODEL, device="cpu", max_length=512,
                 batch_size=8):
        self.model_path = model_path
        self.max_length = max_length
        # 批大小 8 是实测出来的（probe_batch_fine.py / probe_rerank_batch.py）：
        # 4/8/10 都在 17.8–19.8s 的噪声范围内，16→20.7s，32→27.9s，64→39.7s。
        # 加大反而更慢，是 CPU 内存带宽与缓存的问题，不是并行度不够。
        # 也别再想"改成批量就能快 3–5 倍"——这里本来就是批量的，
        # 且 batch=1（真逐条）实测 21.6s，只比 batch=8 的 20.1s 慢 8%。
        self.batch_size = batch_size
        self.device = device
        self._m = None

    @property
    def model(self):
        if self._m is None:
            # 必须置位，否则 sentence-transformers 会去 HF 查最新版本，走代理直接 502
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            try:
                from sentence_transformers import CrossEncoder
                self._m = CrossEncoder(self.model_path, max_length=self.max_length,
                                       device=self.device)
            except Exception as e:
                raise RuntimeError(
                    f"reranker 加载失败（{self.model_path}）：{e}\n"
                    f"若是权重缺失，先在 retrieval/ 下执行：\n"
                    f"  set HF_ENDPOINT=https://hf-mirror.com\n"
                    f"  D:\\Python\\python.exe -c \"from huggingface_hub import snapshot_download as d;"
                    f"d('BAAI/bge-reranker-large')\""
                ) from e
        return self._m

    @staticmethod
    def build_passage(row, seg=None):
        """给切片补上法规名和条号。

        cross-encoder 看到的不该只是一段裸正文——"用人单位应当支付经济补偿"单看不知道
        是哪部法的哪个场景，补上《劳动合同法》第四十六条才判得准。
        seg 给了就只拼这一条，不拼整块切片。
        """
        head = f"《{row['title']}》"
        if seg:
            return head + seg[0] + "\n" + seg[1]
        fa, la = row.get("first_article"), row.get("last_article")
        if fa:
            head += fa
            if la and la != fa:
                head += "至" + la
        return head + "\n" + (row.get("text") or "")

    def score(self, query, rows, batch_size=None, granularity="chunk"):
        """返回与 rows 一一对应的 0-1 相关性分数。

        granularity="article" 时不再把整块切片丢给模型，而是按「第X条」拆开、逐条打分
        取最高分，并把中标的那一条挂到 row["_best_seg"] 上。

        为什么值得这么做：切片是 450 字/60 重叠，一条切片常常横跨 4–6 条法条。
        cross-encoder 的输入上限是 512 token，整块塞进去后每条法条只能分到几十 token，
        真正相关的第十条被埋在末尾就被稀释了。实测《民法典》第一千零八十条至第一千
        零八十四条（真答案 1084 条在末尾）整块打分 0.5249，单独拿 1084 条出来能到 0.9。
        代价是同一个切片要跑多次前向，但每段都短，总 token 量与整块相当。
        """
        if not rows:
            return []
        bs = batch_size or self.batch_size
        if granularity == "chunk":
            pairs = [[query, self.build_passage(r)] for r in rows]
            raw = self.model.predict(pairs, batch_size=bs,
                                     show_progress_bar=False)
            out = []
            for v in raw:
                v = float(v)
                # num_labels=1 的 CrossEncoder 默认已套 Sigmoid；万一没套就自己压一次
                out.append(v if 0.0 <= v <= 1.0 else sigmoid(v))
            return out

        pairs, owner = [], []
        for i, r in enumerate(rows):
            segs = split_articles(r.get("text") or "")
            if not segs:
                pairs.append([query, self.build_passage(r)])
                owner.append((i, None))
                continue
            for seg in segs:
                pairs.append([query, self.build_passage(r, seg)])
                owner.append((i, seg))
        raw = self.model.predict(pairs, batch_size=bs, show_progress_bar=False)

        out = [0.0] * len(rows)
        for (i, seg), v in zip(owner, raw):
            v = float(v)
            v = v if 0.0 <= v <= 1.0 else sigmoid(v)
            if v > out[i]:
                out[i] = v
                rows[i]["_best_seg"] = seg
        return out


# ---------------------------------------------------------------- 排序校正
# cross-encoder 的原始分有两类盲区，必须在排序阶段补回来：

ARTICLE_BONUS = 1.60   # 用户明确写了条号、候选的 [first_no,last_no] 真覆盖该条 → 提权
LAW_BONUS = 1.15       # 用户点名的法规

# 位阶分档。这是本语料最要命的一处：地方法规占 26,550/29,347 = 90.5%，
# cross-encoder 判的是"字面语义相关"，压不住"地方条例字面重合"。
# 实测"小区电梯广告的收益归谁"：《宁波市电梯安全条例》0.9908、《周口市电梯安全管理条例》
# 0.9883 全部顶到《民法典》第二百六十九条（0.94 以下、掉出前 5）前面——那些条例讲的是
# 电梯维保，跟广告收益毫无关系，只是"电梯""广告"两个词撞上了。
# 靠乘法降权救不回来（0.99×0.85 仍压过 0.52），只能分档：国家级优先占位，不足再拿地方补。
TIER_NATIONAL = {"宪法", "法律", "行政法规", "司法解释", "监察法规", "指导性案例"}


def _tier(cat):
    return 0 if cat in TIER_NATIONAL else 1


def _art_key(row):
    """(法规, 条号) —— 同一条法条的身份。

    450 字切片 / 60 字重叠，同一条文常被两片各覆盖一段，两片都能被召回、都会被
    重排打分。不去重的话它们会**各占一个名额**：Top5 里两条其实是同一条，下游
    `context.py` 按 (法规, 条号) 一合并，用户实际只拿到 4 条。
    18 题实测 2 题踩到（股东抽逃出资、房产税），复合题再 1 题。纯浪费，无收益。
    """
    seg = row.get("_best_seg")
    if seg:
        return (row.get("title") or "", str(seg[0]))
    return (row.get("title") or "", row.get("first_no"), row.get("last_no"))


def _rank_key(v, r):
    """分数修正：条号命中、点名法规两类结构化信号。

    为什么不把修正量加进分数：阈值是对"相关性概率"的解释，掺入人为加成后
    0.40 就不再有概率含义了。所以原始分负责过阈值，修正只负责同档内的先后。
    """
    k = v
    if r.get("_article_hit"):
        k *= ARTICLE_BONUS
    if r.get("_law_hit"):
        k *= LAW_BONUS
    return k


def rerank_search(searcher, reranker, query, top=TOP_N, pool=POOL,
                  threshold=THRESHOLD, filters=None, max_per_doc=0, cands=None,
                  tiered=True, granularity="article", auto=True,
                  dedup_article=True, aspects=None, aspect_cands=5,
                  aspect_slots=1):
    """召回 → 重排 → 位阶分档 → 阈值过滤 → 截断，一条完整的检索链。

    返回 (results, info)。results 是 [(score, row, bypass), ...]。
    max_per_doc>0 时限制同一部法规最多占几条，避免 Top5 全是同一部法的相邻切片。
    cands 传入已召回好的候选时跳过召回（评测里要复用同一批候选做多组对照）。
    dedup_article=True 时同一条文只占一个名额（重叠切片会把它召回两次，见 _art_key）。
    aspects 传入复合问题的各个事实段时，为每个事实段补一条"方面代表"（见 _fill_aspects）。

    auto=True 时做**动态重排**：纯条号 + 点名法规的查询（"民法典第577条"）走精确
    直查，完全跳过 cross-encoder。理由不是省时间，是这类查询模型必然出错：
      · 实测「民法典第577条」重排后第 2 名是「第57–62条」（0.9216），分比正确的
        第576–580条（0.8216）还高——cross-encoder 分不清 57 和 577 是两条不同的条；
      · 而 exact_article 用 `d.title IN (laws)` + 条号区间已经能给到 100% 确定的结果，
        再让模型按字面相似度重排，只会往下拉。
    省下的 13–17 秒是副产品。
    """
    if cands is None:
        plan, cands, _, used = searcher.search(query, top=pool, filters=filters)
    else:
        plan, used = None, None

    if auto:
        if plan is None:                      # 传了 cands 时也要判一次，改写很便宜
            try:
                plan = searcher.rewriter.rewrite(query)
            except Exception:
                plan = None
        if plan is not None and plan.articles and plan.laws:
            exact = searcher.exact_article(plan.laws, plan.articles,
                                           filters or Filters())
            ids = [cid for cid, _ in exact]
            if ids:
                rows = searcher.rows_by_ids(ids)
                picked, seen = [], set()
                for r in rows:
                    r["_article_hit"] = True
                    r["_exact_article"] = list(plan.articles)
                    k = _art_key(r)
                    if k in seen:          # 同一区间被切片重复覆盖，只留一片
                        continue
                    seen.add(k)
                    picked.append(r)
                rows = picked
                kept = [(1.0, r, True) for r in rows[:top]]
                return kept, {"n_cand": len(cands), "n_pass": len(rows),
                              "filters": used, "tiered": False,
                              "ranked": [(1.0, r) for r in rows],
                              "skipped": f"exact:{plan.articles}"}

    scores = reranker.score(query, cands, granularity=granularity)

    # 用户限定了地域时不能压地方法规——那时地方规定恰恰是正解
    if plan is not None and getattr(plan, "regions", None):
        tiered = False

    ranked = sorted(zip(scores, cands),
                    key=lambda x: ((_tier(x[1]["category"]) if tiered else 0),
                                   -_rank_key(*x)))

    n_pass = sum(1 for v, r in ranked if v >= threshold or r.get("_article_hit"))
    kept, per_doc, art_keys = [], {}, set()
    for v, r in ranked:
        # 条号精确命中直接放行：用户问"第577条"，库里确有条文覆盖 577 就是命中，
        # 相关性不必再靠概率判断。cross-encoder 在纯数字 query 上会把"第57条"
        # 判得比"第577条"还高（0.894 vs 0.719），靠阈值拦不住。
        bypass = bool(r.get("_article_hit"))
        if not bypass and v < threshold:
            continue
        if dedup_article:
            k = _art_key(r)
            if k in art_keys:
                continue
            art_keys.add(k)
        if max_per_doc:
            k = r["doc_id"]
            if per_doc.get(k, 0) >= max_per_doc:
                continue
            per_doc[k] = per_doc.get(k, 0) + 1
        kept.append((v, r, bypass))
        if len(kept) >= top:
            break

    info = {"n_cand": len(cands), "n_pass": n_pass, "filters": used,
            "ranked": ranked, "tiered": tiered}

    if aspects:
        extras, filled = _fill_aspects(reranker, aspects, kept, ranked,
                                       threshold, aspect_cands, aspect_slots,
                                       granularity, dedup_article)
        kept.extend(extras)
        info["aspects"] = filled
    return kept, info


def _fill_aspects(reranker, aspects, kept, ranked, threshold, cands_per,
                  slots, granularity, dedup_article):
    """给复合问题的每个事实段，从池内补一条"方面代表"。

    实测依据（`probe_aspect_rescore.py`）：「离婚时房子怎么分，孩子归谁」——
    整句打分时第 1084 条（孩子抚养）只有 0.7120、排第 10，被 5 条同主题的
    婚姻家庭编解释压在下面；换成用「孩子归谁」单独打分，它**排第 1，0.8304**。

    为什么能这样：召回用的是 bi-encoder（query 和 doc 各自编码），碎片丢语境就散；
    重排用的是 cross-encoder（query 和条文拼成一条序列），"谁"和"抚养"能直接对上眼。
    所以碎片召不回来的东西，换个子问题当 query 打分反而能认出来。

    代价可控：只对**池内未被选中的前 cands_per 条**重打分，每个方面 1 条，
    约等于整句重排的 1/6 时间；而且不重跑召回、不改融合权重。

    判定"该方面是否已被覆盖"：把 kept 里已入选的条也一起打分（分数会被临时保存/还原，
    不能污染它们的 `_best_seg`——context 靠它取条号）。若方面打分最高的那条已经在
    Top5 里，说明这个方面已经有人代表，跳过；否则从池内补一条。

    返回 (extras, 每个方面的处理结果)，extras 里的 row 带 `_aspect` 标记。
    """
    already = {_art_key(r) for _, r, _ in kept}
    # 候选顺序按整句的排序来，保证"补充"是从整句认为还算相关的条里挑
    rest = [r for _, r in ranked if _art_key(r) not in already]
    base = [r for _, r, _ in kept if not r.get("_aspect")]
    probe = base + rest[:cands_per]
    saved = {id(r): r.get("_best_seg") for r in base}

    extras, report = [], []
    for asp in aspects:
        if not probe:
            report.append((asp, "池内无可补候选", None))
            continue
        scores = reranker.score(asp, probe, granularity=granularity)
        for r in base:                      # 还原，别让方面打分改掉命中条
            if saved.get(id(r)) is not None:
                r["_best_seg"] = saved[id(r)]
        best = max(zip(scores, probe), key=lambda x: x[0])
        sc, row = best
        if _art_key(row) in already:
            report.append((asp, "已有代表", sc))
            continue
        if sc < threshold:
            report.append((asp, "分数不足", sc))
            continue
        row["_aspect"] = asp
        extras.append((sc, row, False))
        already.add(_art_key(row))
        probe = [r for r in probe if _art_key(r) != _art_key(row)]
        report.append((asp, "已补入", sc))
        if len(extras) >= slots * len(aspects):
            break
    return extras, report


def _pct(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return xs[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="*")
    ap.add_argument("--top", type=int, default=TOP_N, help="输出条数")
    ap.add_argument("--pool", type=int, default=POOL, help="送重排的候选数")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--max-per-doc", type=int, default=0, help="同一法规最多取几条，0=不限")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--granularity", choices=["chunk", "article"], default="article",
                    help="chunk=整块切片打分；article=按条拆开逐条打分取最高")
    ap.add_argument("--probe", action="store_true", help="打印分数分布，辅助定阈值")
    args = ap.parse_args()

    from hybrid_search import HybridSearcher

    q = " ".join(args.query).strip()
    if not q and not args.probe:
        ap.error("请给出查询语句")

    s = HybridSearcher()
    rk = Reranker(device=args.device)

    if args.probe:
        probes = ["没满2岁宝宝归谁", "买到假货可以要求几倍赔偿", "民法典第577条",
                  "老板不发工资怎么办", "表见代理构成要件"]
        print("分数分布探测 —— 用于校准阈值")
        print("=" * 72)
        all_top1 = []
        for qq in probes:
            _, cands, _, _ = s.search(qq, top=args.pool)
            sc = rk.score(qq, cands, granularity=args.granularity)
            pairs = sorted(zip(sc, cands), key=lambda x: -x[0])
            all_top1.append(pairs[0][0])
            print(f"\n【{qq}】 候选 {len(cands)}｜"
                  f"min {min(sc):.3f} / 中位 {_pct(sc, .5):.3f} / max {max(sc):.3f}")
            for i, (v, r) in enumerate(pairs[:6], 1):
                mark = "✓" if v >= args.threshold else " "
                print(f"  {mark}{i} {v:.4f} 《{r['title'][:24]}》{r['first_article'] or ''}")
            for i, (v, r) in enumerate(pairs[-3:], len(pairs) - 2):
                print(f"   {i} {v:.4f} 《{r['title'][:24]}》{r['first_article'] or ''}"
                      f"   ← 尾部")
        print("\n" + "=" * 72)
        print(f"各 query 的 Top-1 分数：{[round(x, 3) for x in all_top1]}")
        print(f"当前阈值 {args.threshold}｜参考：阈值取在 Top-1 最低分之下才不至于全灭，"
              f"取在相关/不相关分界附近才不至于灌水")
        return

    kept, info = rerank_search(s, rk, q, top=args.top, pool=args.pool,
                               threshold=args.threshold, max_per_doc=args.max_per_doc,
                               granularity=args.granularity)

    print(f"\n问：{q}")
    print(f"过滤 {info['filters'].describe()}｜候选 {info['n_cand']} → "
          f"过阈值 {info['n_pass']} 条 → 输出 {len(kept)} 条"
          f"{'' if info['tiered'] else '｜已关闭位阶分档'}")
    if not kept:
        print("（无结果：全部候选都低于相关性阈值）")
        return
    for i, (v, r, bypass) in enumerate(kept, 1):
        flag = " [条号命中·免阈值]" if bypass else ""
        art = r["first_article"] or ""
        if r.get("last_article") and r["last_article"] != r["first_article"]:
            art += "–" + r["last_article"]
        seg = r.get("_best_seg")
        if seg:   # 条级打分中标的法条，可以直接拿来当引用出处
            art = f"{art}（命中 {seg[0]}）"
        print(f"\n{i}. [{v:.4f}] 《{r['title']}》{art}{flag}")
        print(f"   {r['category']}｜{r['publish_date'] or '-'}｜{r['validity']}")
        body = ((seg[1] if seg else None) or r["text"] or "").replace("\n", " ")
        print(f"   {body[:180]}{'…' if len(body) > 180 else ''}")


if __name__ == "__main__":
    main()
