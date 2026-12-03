# -*- coding: utf-8 -*-
"""检索层的数据契约，以及"给模型看的长什么样"。

三件事分清楚：
    Hit              一条命中（一部法规的一个条号切片）
    RetrievalResult  一次检索的全部结果（可能降级、可能为空）
    to_text()        拼成 agent_context 需要的 `rag_text`（纯文本，带出处）

为什么渲染放在这一层：格式是"给模型读的证据"，和检索质量是一体的。
换渲染格式会直接影响引用准确率，所以它得跟 hits 的定义放在一起，
而不是散落在编排层里靠字符串拼接。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


# --------------------------------------------------------------------- 命中
@dataclass
class Hit:
    title: str = ""
    article: str = ""            # "第五十条" / "第二百八十二条"
    text: str = ""               # 切片正文（法条原文）
    category: str = ""           # 法律 / 行政法规 / 司法解释 / 地方法规 …
    region: str = ""
    publish_date: str = ""
    validity: str = ""           # 有效 / 已废止 / 已修改 …
    score: float = 0.0
    chunk_id: str = ""
    doc_id: str = ""
    routes: list[str] = field(default_factory=list)   # bm25 / dense
    article_hit: bool = False    # 条号命中（问题里点名了条号）

    @property
    def cite(self) -> str:
        art = (self.article or "").strip()
        return f"《{self.title}》{art}" if art else f"《{self.title}》"

    def meta_line(self) -> str:
        bits = [self.category or "未分类"]
        if self.region:
            bits.append(self.region)
        if self.publish_date:
            bits.append(self.publish_date)
        if self.validity:
            bits.append(self.validity)
        return "｜".join(bits)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_raw(raw: dict) -> "Hit":
        """把 LAW_RAG 的原始 hit（下划线私有字段）转成契约对象。"""
        art = raw.get("first_article") or raw.get("article") or ""
        last = raw.get("last_article") or ""
        if last and last != art:
            art = f"{art}至{last}" if art else last
        return Hit(
            title=raw.get("title") or "",
            article=art,
            text=raw.get("text") or "",
            category=raw.get("category") or "",
            region=raw.get("region") or "",
            publish_date=raw.get("publish_date") or "",
            validity=raw.get("validity") or "",
            score=float(raw.get("_score") or raw.get("score") or 0.0),
            chunk_id=raw.get("chunk_id") or "",
            doc_id=raw.get("doc_id") or "",
            routes=list(raw.get("_routes") or []),
            article_hit=bool(raw.get("_article_hit")),
        )


# --------------------------------------------------------------------- 结果
@dataclass
class RetrievalResult:
    query: str = ""
    hits: list[Hit] = field(default_factory=list)
    degraded: bool = False       # 引擎不可用（缺依赖/库不存在），不是"没检索到"
    skipped: bool = False        # 本任务不需要检索
    reason: str = ""             # 降级/跳过的原因，给上层打标记用
    elapsed_ms: int = 0
    filters: str = ""
    cached: bool = False
    trace: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.degraded and not self.skipped

    @property
    def empty(self) -> bool:
        return not self.hits

    def brief(self) -> str:
        if self.skipped:
            return "跳过检索"
        if self.degraded:
            return f"检索不可用：{self.reason}"
        return f"{len(self.hits)} 条命中（{self.elapsed_ms}ms）"

    # ------------------------------------------------------------------ 渲染
    def to_text(self, max_chars: int = 0, max_hits: int = 0) -> str:
        """拼成给模型的召回纯文本。空结果返回空串，由上层显式说明"未命中"。"""
        hits = self.hits[:max_hits] if max_hits > 0 else self.hits
        if not hits:
            return ""
        blocks: list[str] = []
        for i, h in enumerate(hits, 1):
            head = f"【法条{i}】{h.cite}｜{h.meta_line()}"
            body = (h.text or "").strip()
            blocks.append(f"{head}\n{body}")
        text = "\n\n".join(blocks)
        if max_chars > 0 and len(text) > max_chars:
            text = text[:max_chars].rstrip() + f"\n…（召回内容过长，已截断 {len(text) - max_chars} 字）"
        return text

    def to_dict(self) -> dict:
        d = asdict(self)
        d["brief"] = self.brief()
        return d


def merge_results(results: list[RetrievalResult], *, max_hits: int = 0) -> list[Hit]:
    """多任务检索结果合并：按 (法规, 条号) 去重，保留最高分，按分数降序。

    为什么要去重：四个子任务很可能都检到《劳动法》第五十条，
    合并后重复贴四遍既费 token，也会让模型误以为"有多条依据"。
    """
    best: dict[tuple[str, str], Hit] = {}
    for r in results:
        if not r or r.degraded or r.skipped:
            continue
        for h in r.hits:
            key = (h.title, h.article or h.text[:40])
            cur = best.get(key)
            if cur is None or h.score > cur.score:
                best[key] = h
    out = sorted(best.values(), key=lambda h: -h.score)
    return out[:max_hits] if max_hits > 0 else out


def render_hits(hits: list[Hit], *, max_chars: int = 0, max_hits: int = 0,
                start: int = 1) -> str:
    """把一组 hit 渲染成文本块（合并后用，所以编号可续接）。"""
    if not hits:
        return ""
    if max_hits > 0:
        hits = hits[:max_hits]
    blocks = []
    for i, h in enumerate(hits, start):
        head = f"【法条{i}】{h.cite}｜{h.meta_line()}"
        blocks.append(f"{head}\n{(h.text or '').strip()}")
    text = "\n\n".join(blocks)
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + f"\n…（召回内容过长，已截断 {len(text) - max_chars} 字）"
    return text
