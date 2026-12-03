# -*- coding: utf-8 -*-
"""附件接入：类型识别 + 保真抽取文本。

原则
----
1. 抽出来的是「原文的完整文字」，不摘要、不截断、不重排段落。
2. 抽不动就明确报错（含怎么修），绝不静默返回空串——空串会让下游把
   "合同扫描件" 当成 "用户没说话"。
3. 扫描件（PDF 无文字层）不在这里 OCR，只标记 needs_ocr，交给视觉节点。

依赖说明
--------
Word  用标准库 zipfile + ElementTree 直接读 word/document.xml，不依赖 python-docx。
PDF   依次尝试 pymupdf(fitz) / pdfplumber / pypdf，有一个就能跑。
"""
from __future__ import annotations

import hashlib
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from lca_core.llm import detect_mime
from .types import Attachment

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".log", ".xml", ".html", ".htm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
DOCX_EXTS = {".docx", ".docm", ".dotx"}
PDF_EXTS = {".pdf"}
LEGACY_DOC_EXTS = {".doc", ".wps", ".rtf"}

_ERROR_HINT = {
    "doc": "旧版 .doc 是二进制复合文档，纯 Python 解不开。请用 Word/WPS 另存为 .docx，"
           "或安装 LibreOffice 后用 soffice --convert-to docx 批量转换。",
    "pdf": "缺少 PDF 解析库。任选一个安装即可：pip install pymupdf（推荐，还能渲染扫描件）"
           " / pdfplumber / pypdf。",
}


# ------------------------------------------------------------------ 基础工具
def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def sniff_kind(path: str | Path) -> tuple[str, str]:
    """返回 (kind, mime)。以文件头为准，扩展名只作兜底。"""
    p = Path(path)
    ext = p.suffix.lower()
    try:
        with open(p, "rb") as fh:
            head = fh.read(512)
    except OSError:
        head = b""

    if head.startswith(b"%PDF"):
        return "pdf", "application/pdf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(p) as z:
                names = set(z.namelist())
            if "word/document.xml" in names:
                return "docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            if ext in DOCX_EXTS:
                return "docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        except (zipfile.BadZipFile, OSError):
            pass
        return "unsupported", "application/zip"
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return ("docx", "application/msword") if ext in DOCX_EXTS else ("unsupported", "application/msword")
    if head[:4] in (b"\x89PNG", b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"GIF8", b"RIFF", b"BM"):
        return "image", detect_mime(head)
    if head[:2] == b"\xff\xd8":
        return "image", "image/jpeg"

    if ext in DOCX_EXTS:
        return "docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if ext in PDF_EXTS:
        return "pdf", "application/pdf"
    if ext in IMAGE_EXTS:
        return "image", detect_mime(head)
    if ext in TEXT_EXTS:
        return "text", "text/plain"
    if ext in LEGACY_DOC_EXTS:
        return "unsupported", "application/msword"
    return "unsupported", "application/octet-stream"


def read_text_file(path: str | Path) -> str:
    """按常见编码依次尝试，保留原始换行与全部字符。"""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "utf-16", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# ------------------------------------------------------------------ Word
def extract_docx_text(path: str | Path) -> str:
    """按文档顺序拼接段落。表格单元格里的段落同样在 w:p 流里，会被自然带上。

    注意嵌套段落（文本框）：外层 w:p 内还会套 w:p，直接遍历会重复取字，所以要
    跳过"祖先里已经有 w:p"的节点。
    """
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        xml = z.read("word/document.xml")
        extra = []
        # 脚注/尾注常出现在合同里，能取就取，取不到不影响主流程
        for part in ("word/footnotes.xml", "word/endnotes.xml"):
            if part in names:
                extra.append(z.read(part))

    root = ET.fromstring(xml)
    paras = _paragraphs_in_order(root)

    for blob in extra:
        try:
            sub = ET.fromstring(blob)
        except ET.ParseError:
            continue
        more = _paragraphs_in_order(sub)
        if more:
            paras.append("[脚注/尾注]")
            paras.extend(more)

    return "\n".join(paras).strip()


def _paragraphs_in_order(root: ET.Element) -> list[str]:
    parent_of = {child: parent for parent in root.iter() for child in parent}
    out: list[str] = []
    for p in root.iter(W + "p"):
        if _has_p_ancestor(p, parent_of):
            continue      # 嵌套段落由外层负责收字
        buf: list[str] = []
        for node in p.iter():
            tag = node.tag
            if tag == W + "t":
                buf.append(node.text or "")
            elif tag == W + "tab":
                buf.append("\t")
            elif tag in (W + "br", W + "cr"):
                buf.append("\n")
            elif tag == W + "noBreakHyphen":
                buf.append("-")
        text = "".join(buf)
        for line in text.split("\n"):
            line = line.rstrip()
            if line.strip():
                out.append(line)
    return out


def _has_p_ancestor(node: ET.Element, parent_of: dict) -> bool:
    cur = parent_of.get(node)
    depth = 0
    while cur is not None and depth < 8:
        if cur.tag == W + "p":
            return True
        cur = parent_of.get(cur)
        depth += 1
    return False


# ------------------------------------------------------------------ PDF
def extract_pdf_text(path: str | Path) -> tuple[str, list[int]]:
    """返回 (全文, 无文字层的页码列表[1-based])。"""
    p = str(path)
    last: Exception | None = None
    for loader in (_pdf_fitz, _pdf_pdfplumber, _pdf_pypdf):
        try:
            return loader(p)
        except ModuleNotFoundError as exc:
            last = exc
            continue
        except Exception as exc:  # 文件损坏或加密：换下一个解析器再试
            last = exc
            continue
    if isinstance(last, ModuleNotFoundError):
        raise RuntimeError(_ERROR_HINT["pdf"]) from last
    raise RuntimeError(f"PDF 解析失败：{last}") from last


def _pdf_fitz(p: str):
    import fitz  # type: ignore
    pages = []
    with fitz.open(p) as doc:
        for page in doc:
            pages.append(page.get_text("text") or "")
    return _join_pages(pages)


def _pdf_pdfplumber(p: str):
    import pdfplumber  # type: ignore
    pages = []
    with pdfplumber.open(p) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return _join_pages(pages)


def _pdf_pypdf(p: str):
    from pypdf import PdfReader  # type: ignore
    reader = PdfReader(p)
    pages = [(page.extract_text() or "") for page in reader.pages]
    return _join_pages(pages)


_NO_TEXT_THRESHOLD = 10   # 一页只剩页码/水印时视为没有文字层


def _join_pages(pages: list[str]) -> tuple[str, list[int]]:
    blank = [i + 1 for i, t in enumerate(pages) if len(re.sub(r"\s", "", t or "")) < _NO_TEXT_THRESHOLD]
    text = "\n\n".join(t.strip() for t in pages if t and t.strip())
    return text.strip(), blank


def render_pdf_pages(path: str | Path, pages: list[int], dpi: int = 150) -> list[tuple[int, bytes]]:
    """把指定页渲染成 PNG。只有装了 pymupdf 才能做，用于扫描件转视觉理解。"""
    import fitz  # type: ignore

    out: list[tuple[int, bytes]] = []
    with fitz.open(str(path)) as doc:
        for no in pages:
            if not (1 <= no <= doc.page_count):
                continue
            pix = doc[no - 1].get_pixmap(dpi=dpi)
            out.append((no, pix.tobytes("png")))
    return out


# ------------------------------------------------------------------ 入口
def load_attachment(path: str | Path, max_mb: float = 0, vision_max_mb: float = 8.0) -> Attachment:
    """单个附件 -> Attachment。任何异常都收敛成 status=error，不抛出。"""
    p = Path(path)
    name = p.name
    if not p.exists():
        return Attachment(name=name, path=str(p), status="error", note="文件不存在")
    size = p.stat().st_size
    if max_mb and size > max_mb * 1024 * 1024:
        return Attachment(name=name, path=str(p), size=size, status="error",
                          note=f"文件超过 {max_mb:g}MB 上限")

    kind, mime = sniff_kind(p)
    att = Attachment(name=name, path=str(p), kind=kind, mime=mime, size=size,
                     sha256=file_sha256(p))

    try:
        if kind == "text":
            att.text = read_text_file(p)
        elif kind == "docx":
            att.text = extract_docx_text(p)
        elif kind == "pdf":
            att.text, att.pages_without_text = extract_pdf_text(p)
            if att.pages_without_text:
                att.needs_ocr = True
                att.note = f"第 {'/'.join(map(str, att.pages_without_text[:8]))} 页无文字层"
        elif kind == "image":
            raw = p.read_bytes()
            if size <= vision_max_mb * 1024 * 1024:
                att.image_bytes = raw
                att.mime = detect_mime(raw, att.mime)
            else:
                att.note = f"图片超过 {vision_max_mb:g}MB，未载入内存"
            att.text = ""
        else:
            att.status = "error"
            hint = _ERROR_HINT.get("doc") if p.suffix.lower() in LEGACY_DOC_EXTS else \
                f"暂不支持的类型（{p.suffix or '无扩展名'}）"
            att.note = hint
    except Exception as exc:                      # noqa: BLE001 —— 附件失败不能拖垮整轮
        att.status = "error"
        att.note = f"{type(exc).__name__}: {exc}"

    att.n_chars = len(att.text or "")
    if att.status == "ok" and kind in ("text", "docx", "pdf") and att.n_chars == 0 and not att.needs_ocr:
        att.note = att.note or "未提取到任何文字（可能是空文档或纯图片页）"
    return att


def load_attachments(paths: list[str], max_count: int = 10, max_mb: float = 30,
                     vision_max_mb: float = 8.0) -> tuple[list[Attachment], list[str]]:
    """批量载入 + 内容级去重（同一份文件被传两次只算一次）。"""
    errors: list[str] = []
    if max_count and len(paths) > max_count:
        errors.append(f"附件数量 {len(paths)} 超过上限 {max_count}，仅处理前 {max_count} 个")
        paths = paths[:max_count]

    out: list[Attachment] = []
    seen: dict[str, str] = {}
    for raw in paths:
        att = load_attachment(raw, max_mb=max_mb, vision_max_mb=vision_max_mb)
        if att.sha256:
            if att.sha256 in seen:
                att.status = "duplicate"
                att.note = f"与「{seen[att.sha256]}」内容相同，已跳过"
                att.text = ""
                att.n_chars = 0
                att.image_bytes = None
            else:
                seen[att.sha256] = att.name
        if att.status == "error":
            errors.append(f"{att.name}: {att.note}")
        out.append(att)
    return out, errors


def mark_primary(atts: list[Attachment], text_len: int) -> str:
    """判定「主体信息」落在哪：返回 primary kind（text / docx / pdf / image）。

    规则（宁可把图当主角，也不要漏读）：
      1. 用户手打了 >= 30 字，文字就是主体；
      2. 否则有图片且没有可用长文档 → 图是主体；
      3. 否则取字符数最多的文档；
      4. 全空 → 仍以图为准（交给视觉兜底）。
    """
    docs = [a for a in atts if a.status == "ok" and a.kind in ("docx", "pdf", "text") and a.n_chars > 0]
    images = [a for a in atts if a.status == "ok" and a.kind == "image"]

    if text_len >= 30:
        primary = "text"
        for a in docs:
            a.is_primary = False
    elif images and not any(a.n_chars >= 200 for a in docs):
        primary = "image"
        images[0].is_primary = True
    elif docs:
        best = max(docs, key=lambda a: a.n_chars)
        best.is_primary = True
        primary = best.kind
    elif images:
        primary = "image"
        images[0].is_primary = True
    else:
        primary = "text"
    return primary


def looks_like_document_image(att: Attachment) -> bool:
    """文件名里带扫描/合同/截图字样的图片，视觉提示词会更偏向逐字转写。"""
    n = (att.name or "").lower()
    cues = ("扫描", "扫描件", "合同", "协议", "判决", "裁定", "发票", "截图", "scan", "receipt", "contract", "screenshot")
    return any(c in n for c in cues)


def summarize_attachments(atts: list[Attachment]) -> list[dict]:
    return [a.to_dict() for a in atts]
