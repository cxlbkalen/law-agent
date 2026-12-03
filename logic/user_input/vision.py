# -*- coding: utf-8 -*-
"""图片/扫描件理解：多模态模型做「事实转写 + 意图识别」，不做法律结论。

为什么单独一层，而不是直接把图丢给主模型
--------------------------------------
1. 主链路吃的是纯文本（检索、脱敏、审计都基于文本），图必须先落成文字；
2. 视觉任务是"描述与转写"，法律任务是"适用与论证"，两者提示词与温度要求完全不同；
3. 视觉调用失败时要有明确的降级路径（标记待重试），不能把整轮对话搞挂。

输出结构见 VisionResult：kind/transcript/scene/intent/legal_domain/... 
其中 transcript 要求逐字转写，一个字都不能概括——合同金额、条号、日期错一个字，
后面的检索就全歪了。
"""
from __future__ import annotations

import json

from lca_core.llm import ChatClient, LLMError, parse_json_loose
from .attachments import render_pdf_pages
from .types import Attachment, VisionResult

SYSTEM = (
    "你是法律咨询平台的材料理解模块。你的唯一职责是：把图片里的信息如实转写成文字，"
    "并判断用户想咨询什么法律问题。\n"
    "铁律：\n"
    "1. 只写画面中真实存在或可直接推断的内容，看不出来就写「不确定」，严禁编造。\n"
    "2. 不给出任何法律结论、胜负判断、赔偿金额估算或行动建议——那是下游律师模型的活。\n"
    "3. 图中一切可读文字必须逐字转写：金额、日期、编号、条号、签名、印章文字都不能省，"
    "不能概括，不能改写错别字。\n"
    "4. 输出必须是合法 JSON，不要 markdown 围栏，不要多余解释。"
)

SCHEMA_HINT = """{
  "kind": "scene_photo | document_scan | screenshot | other",
  "transcript": "图中全部可见文字的逐字转写；没有文字则为空串",
  "scene": "客观事实描述：谁、在哪、发生了什么、有哪些可见痕迹（伤情/损坏/时间地点标识/人物关系）",
  "intent": "用户想解决的法律问题，一句话，用用户的口吻",
  "legal_domain": ["婚姻家庭", "劳动争议", "合同纠纷", "侵权责任", "刑事", "消费者权益", "物权与不动产", "借贷与金融", "行政", "其他"],
  "parties": ["图中涉及的主体，如 用人单位/房东/买家/保险公司"],
  "key_facts": ["对法律判断有影响的关键事实，逐条，一句话一条"],
  "timeline": [{"time": "如 2025-03-01 或 三天前", "event": "发生了什么"}],
  "questions": ["用户可能想问的具体问题，1-3 条"],
  "visible_risks": ["图中提示的风险点，如 已过保修期 / 签字处空白 / 日期被涂改"],
  "urgency": "low | medium | high",
  "confidence": 0.0
}"""

IMAGE_PROMPT = """请阅读这张图片并输出 JSON。

判定 kind 的规则：
- 照片拍的是现场/伤情/物品/房屋等真实场景 → scene_photo
- 拍的是合同、判决书、票据、通知、病历等纸质或电子文件 → document_scan
- 是聊天记录、网页、APP 界面的截屏 → screenshot
- 以上都不像 → other

如果是 document_scan 或 screenshot，transcript 必须是全文逐字转写（保留条款编号、
金额、日期、当事人名称）；如果是 scene_photo，transcript 只放画面里出现的招牌、
门牌、单据等零散文字，scene 要写清时间地点与可见证据。

{schema}

用户随图附带的文字（可能为空，用于理解意图，不要照抄进 scene）：
{hint}
"""

PDF_PROMPT = """这是同一份 PDF 的第 {pages} 页（按顺序给出）。这份 PDF 没有文字层，需要你代做 OCR。

请输出 JSON：
- kind 固定为 document_scan
- transcript：把所有页的文字按「第N页：...」逐字转写，保留条款编号、金额、日期、
  当事人名称、印章文字；分页不清就按语义分段，不要漏行
- scene：一句话说明这是什么文件（如"房屋租赁合同，共3页，含手写补充条款"）
- intent：用户上传这份文件多半想问的法律问题
- parties / key_facts / timeline / questions / visible_risks / urgency / confidence 按实际情况填

{schema}
"""


class VisionUnavailable(RuntimeError):
    """没配视觉模型，或图片无法送入模型。"""


def _as_list(v) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        v = [x.strip() for x in v.replace("；", ";").split(";")]
    if isinstance(v, (list, tuple)):
        return [str(x).strip() for x in v if str(x).strip()]
    return [str(v)]


def _as_timeline(v) -> list[dict]:
    if not isinstance(v, list):
        return []
    out = []
    for item in v:
        if isinstance(item, dict):
            out.append({"time": str(item.get("time", "")).strip(),
                        "event": str(item.get("event", "")).strip()})
        elif isinstance(item, str):
            out.append({"time": "", "event": item.strip()})
    return [x for x in out if x["event"]]


class VisionAnalyzer:
    def __init__(self, client: ChatClient | None, max_pdf_pages: int = 3):
        self.client = client
        self.max_pdf_pages = max_pdf_pages

    @property
    def available(self) -> bool:
        return self.client is not None

    # ------------------------------------------------------------------
    def analyze(self, att: Attachment, hint: str = "") -> VisionResult:
        if att.kind == "image":
            if not att.image_bytes:
                return VisionResult(kind="other", error=att.note or "图片未载入内存")
            return self._call(IMAGE_PROMPT.format(schema=SCHEMA_HINT, hint=hint or "（无）"),
                              [(att.image_bytes, att.mime)], att.name)
        if att.kind == "pdf" and att.needs_ocr:
            pages = att.pages_without_text[: self.max_pdf_pages] or \
                    list(range(1, min(self.max_pdf_pages, 1) + 1))
            return self.analyze_pdf(att, pages, hint)
        return VisionResult(kind="other", error="该附件不需要视觉理解")

    def analyze_pdf(self, att: Attachment, pages: list[int], hint: str = "") -> VisionResult:
        if not self.available:
            return VisionResult(kind="document_scan", error="未配置视觉模型，扫描件无法转写")
        try:
            shots = render_pdf_pages(att.path, pages or [1])
        except Exception as exc:  # noqa: BLE001
            return VisionResult(kind="document_scan",
                                error=f"扫描件渲染失败（需 pymupdf）：{type(exc).__name__}: {exc}")
        if not shots:
            return VisionResult(kind="document_scan", error="没有可渲染的页面")
        prompt = PDF_PROMPT.format(schema=SCHEMA_HINT,
                                   pages="/".join(str(p) for p, _ in shots))
        res = self._call(prompt, [(raw, "image/png") for _, raw in shots], att.name)
        res.kind = "document_scan"
        if hint and not res.intent:
            res.intent = hint.strip()[:200]
        return res

    # ------------------------------------------------------------------
    def _call(self, prompt: str, images: list[tuple[bytes, str]], name: str) -> VisionResult:
        if not self.available:
            return VisionResult(kind="other", error="未配置视觉模型（VISION_MODEL 为空）")
        try:
            # 转写整页文字本身很占 token，再给思考模型的推理留出余量
            text = self.client.vision(prompt, images, max_tokens=3072)
        except LLMError as exc:
            return VisionResult(kind="other", error=f"视觉模型调用失败：{exc}")
        except Exception as exc:  # noqa: BLE001
            return VisionResult(kind="other", error=f"视觉模型异常：{type(exc).__name__}: {exc}")

        try:
            data = parse_json_loose(text)
            if isinstance(data, list) and data and isinstance(data[0], dict):
                data = data[0]
        except LLMError:
            # 模型没按 JSON 答：退化成"把回答当描述"，总比丢掉整张图好
            return VisionResult(kind="other", scene=text.strip()[:4000],
                                model=self.client.cfg.model,
                                error="模型未返回 JSON，已按自由文本降级")

        if not isinstance(data, dict):
            return VisionResult(kind="other", scene=str(data)[:2000], model=self.client.cfg.model)

        kind = str(data.get("kind") or "other").strip().lower()
        if kind not in ("scene_photo", "document_scan", "screenshot", "other"):
            kind = "other"
        try:
            conf = float(data.get("confidence") or 0)
        except (TypeError, ValueError):
            conf = 0.0
        urgency = str(data.get("urgency") or "low").lower()
        if urgency not in ("low", "medium", "high"):
            urgency = "low"

        return VisionResult(
            kind=kind,
            transcript=str(data.get("transcript") or "").strip(),
            scene=str(data.get("scene") or "").strip(),
            intent=str(data.get("intent") or "").strip(),
            legal_domain=_as_list(data.get("legal_domain")),
            parties=_as_list(data.get("parties")),
            key_facts=_as_list(data.get("key_facts")),
            timeline=_as_timeline(data.get("timeline")),
            questions=_as_list(data.get("questions")),
            visible_risks=_as_list(data.get("visible_risks")),
            urgency=urgency,
            confidence=max(0.0, min(1.0, conf)),
            model=self.client.cfg.model if self.client else "",
        )


def merge_case_hint(vision_results: list[VisionResult]) -> dict:
    """多张图/多页的识别结果合成一个 case_hint，供下游路由用。"""
    def uniq(seq):
        out = []
        for x in seq:
            if x and x not in out:
                out.append(x)
        return out

    domains, parties, questions, risks, intents = [], [], [], [], []
    urgency = "low"
    for v in vision_results:
        if not v.ok:
            continue
        domains += v.legal_domain
        parties += v.parties
        questions += v.questions
        risks += v.visible_risks
        if v.intent:
            intents.append(v.intent)
        urgency = max(urgency, v.urgency, key=lambda x: {"low": 0, "medium": 1, "high": 2}.get(x, 0))
    if not any([domains, parties, questions, intents]):
        return {}
    return {
        "intent": "；".join(uniq(intents)[:2]),
        "legal_domain": uniq(domains)[:4],
        "parties": uniq(parties)[:6],
        "questions": uniq(questions)[:5],
        "visible_risks": uniq(risks)[:6],
        "urgency": urgency,
        "source": "vision",
    }


def dumps(res: VisionResult) -> str:
    return json.dumps(res.to_dict(), ensure_ascii=False, indent=2)
