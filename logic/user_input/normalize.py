# -*- coding: utf-8 -*-
"""归一化：把「用户文字 + 各附件转写 + 图片/扫描件理解结果」拼成一份保真纯文本。

三条硬规矩
----------
1. 不丢字：任何来源的文字都进正文，不做摘要、不做截断、不做"取前 N 字"。
2. 保序：用户原话在前，附件按上传顺序在后，视觉理解块跟在它对应的附件后。
3. 留痕：每段前面带来源标记，出了争议能回溯是哪份材料说的。

唯一被允许的"压缩"是空白字符整理（去掉零宽字符、行尾空格、连续空行合并到两个），
它不改变任何语义字符。
"""
from __future__ import annotations

import hashlib
import re

from .types import Attachment, VisionResult

_ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff\u00ad"
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """只做安全清理，不动语义字符。"""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00a0", " ").replace("\u3000", " ")
    s = s.translate({ord(c): None for c in _ZERO_WIDTH})
    s = _CTRL.sub("", s)
    s = "\n".join(line.rstrip() for line in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def norm_body(text: str) -> str:
    """归一正文：只留语义字符，用于长度判定与包含关系判断。

    注意别拿 fingerprint() 的返回值做长度/包含判断——那是 SHA1 十六进制串，
    长度恒为 40、也不具备包含语义。早期版本踩过这个坑：
    "谢谢" 被判成 40 字，重复检测直接把它当成长文本处理。
    """
    return re.sub(r"[^\u4e00-\u9fff\u3400-\u4dbfa-zA-Z0-9]+", "", (text or "").lower())


def fingerprint(text: str) -> str:
    """内容指纹：只保留中日韩文字、字母、数字，抹平空白与标点差异。"""
    return hashlib.sha1(norm_body(text).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = 2) -> set[str]:
    s = norm_body(text)
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def overlap_coef(a: set[str], b: set[str]) -> float:
    """重叠系数 = 交集 / 较小集合。

    Jaccard 对长度差很敏感：用户把同一句话补了半句，Jaccard 会掉到 0.6，
    但"是不是同一件事"的答案显然还是是。查重场景用重叠系数更贴题意。
    """
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def dedup_paragraphs(text: str, min_chars: int = 20) -> tuple[str, int]:
    """同一段话被粘贴两遍时只留第一次出现的位置。短句（<20字）不参与，避免误杀。"""
    blocks = re.split(r"\n\s*\n", text)
    seen: set[str] = set()
    kept: list[str] = []
    dropped = 0
    for blk in blocks:
        body = blk.strip()
        if not body:
            continue
        if len(body) >= min_chars:
            fp = fingerprint(body)
            if fp in seen:
                dropped += 1
                continue
            seen.add(fp)
        kept.append(body)
    return "\n\n".join(kept), dropped


_Q_HEAD = re.compile(r"(?:^|\n)\s*(?:\d{1,2}[.、)）]|[一二三四五六七八九十]{1,2}[、.]|问[:：]|Q\d*[:：])")


def split_questions(text: str, limit: int = 8, min_chars: int = 4) -> list[str]:
    """抽出用户真正在问的句子。只用于下游多问题拆解提示，不替换正文。"""
    if not text:
        return []
    body = re.sub(r"【[^】]{0,40}】", " ", text)
    parts: list[str] = []
    for seg in re.split(r"[。！？!?；;\n]+", body):
        seg = seg.strip(" ，,、：:")
        if len(seg) >= min_chars:
            parts.append(seg)

    # 带编号的列表另算一份（用户常用 "1. 我该起诉谁 2. 能赔多少"）
    numbered = [m.strip(" ，,、：:") for m in _Q_HEAD.split(body)[1:]]
    cues = ("吗", "呢", "怎么", "如何", "能否", "可以", "是否", "多少", "多久", "谁", "什么", "几")
    out: list[str] = []
    for seg in parts + [n for n in numbered if len(n) >= min_chars]:
        if len(seg) > 120:
            seg = seg[:120]
        if seg not in out:
            out.append(seg)
    # 有疑问词的优先，其次按出现顺序
    scored = sorted(enumerate(out), key=lambda x: (0 if any(c in x[1] for c in cues) else 1, x[0]))
    return [s for _, s in scored][:limit]


def _img_placeholder(att: Attachment, idx: int) -> str:
    if att.note:
        return f"【附件{idx}｜{att.name}｜图片】\n（{att.note}）"
    return f"【附件{idx}｜{att.name}｜图片】\n（图片内容见下方识别结果）"


def assemble(user_text: str,
             attachments: list[Attachment],
             visions: list[tuple[Attachment, VisionResult]],
             case_hint: dict | None = None) -> str:
    """拼装最终正文。空来源直接跳过，不写空标题。"""
    blocks: list[str] = []

    ut = clean_text(user_text)
    if ut:
        blocks.append(f"【用户输入】\n{ut}")

    vision_by_name = {a.name: v for a, v in visions}

    idx = 0
    for att in attachments:
        if att.status in ("duplicate", "skipped"):
            continue
        idx += 1
        if att.kind == "image":
            v = vision_by_name.get(att.name)
            if v is not None:
                blocks.append(f"【附件{idx}｜{att.name}｜图片】\n" + v.to_text(idx))
            else:
                blocks.append(_img_placeholder(att, idx))
            continue

        label = {"docx": "Word", "pdf": "PDF", "text": "文本"}.get(att.kind, att.kind)
        if att.status == "error":
            blocks.append(f"【附件{idx}｜{att.name}｜{label}】\n（未能读取：{att.note}）")
            continue
        body = clean_text(att.text)
        if body:
            note = f"｜{att.note}" if att.note else ""
            blocks.append(f"【附件{idx}｜{att.name}｜{label}｜{att.n_chars}字{note}】\n{body}")

    # 扫描件无文字层时，视觉转写块也要能落进正文
    for att, v in visions:
        if att.kind == "image":
            continue
        blocks.append(f"【附件｜{att.name}｜扫描页识别】\n" + v.to_text(0))

    if case_hint:
        bits = []
        if case_hint.get("intent"):
            bits.append(f"诉求：{case_hint['intent']}")
        if case_hint.get("legal_domain"):
            bits.append("可能涉及：" + "、".join(case_hint["legal_domain"]))
        if case_hint.get("urgency") and case_hint["urgency"] != "low":
            bits.append(f"紧急度：{case_hint['urgency']}")
        if bits:
            blocks.append("【图片意图识别】\n" + "\n".join(bits))

    return "\n\n".join(b for b in blocks if b.strip()).strip()


def content_mode(user_text: str, attachments: list[Attachment], primary: str) -> str:
    """给下游一个粗粒度的模态标签，用于选提示词与路由。"""
    has_doc = any(a.status == "ok" and a.kind in ("docx", "pdf", "text") and a.n_chars > 0 for a in attachments)
    has_img = any(a.status == "ok" and a.kind == "image" for a in attachments)
    typed = len(clean_text(user_text)) >= 10
    kinds = sum((has_doc, has_img, typed))
    if kinds >= 2:
        return "mixed"
    if has_img and primary == "image":
        return "image"
    if has_doc:
        return "document"
    return "text"
