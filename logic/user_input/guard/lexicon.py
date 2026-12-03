# -*- coding: utf-8 -*-
"""词表加载：一行一个「信号词」。

词表的角色已经变了——它不再决定拦不拦，只决定**哪句话要送模型判**，以及给模型
一个注意力提示。所以格式也简化了，只有三个字段：

    #@layer strong          strong=违禁交易/黑产这类强信号，weak=法律高频术语
    #@category illegal_trade

    办假证<TAB>illegal_trade<TAB>伪造证件
    re:1[3-9]\\d{9}<TAB>pii<TAB>手机号（正则词条用 re: 前缀）

不用 tab 也行，`||` 分隔同样支持；空格分隔的不认（很多现成词库用空格，
会和带空格的短语混淆）。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

LAYERS = ("strong", "weak")
_LAYER_ALIAS = {"strong": "strong", "weak": "weak", "hard": "strong", "soft": "weak"}


@dataclass
class LexEntry:
    word: str
    category: str = "other"
    note: str = ""
    layer: str = "strong"        # strong / weak
    source: str = ""

    def to_dict(self) -> dict:
        return {"word": self.word, "category": self.category,
                "note": self.note, "layer": self.layer, "source": self.source}


@dataclass
class Lexicon:
    entries: list[LexEntry] = field(default_factory=list)
    version: str = ""
    files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def by_layer(self, layer: str) -> list[LexEntry]:
        return [e for e in self.entries if e.layer == layer]

    def stats(self) -> dict:
        return {"strong": len(self.by_layer("strong")),
                "weak": len(self.by_layer("weak")),
                "total": len(self.entries),
                "files": self.files, "version": self.version,
                "warnings": self.warnings}


def _parse_directives(line: str, cur: dict) -> dict:
    """支持 `#@layer=weak` 与 `#@layer weak` 两种写法，可一行多条。"""
    tokens = line[2:].strip().replace(";", " ").split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if "=" in tok:
            k, v = tok.split("=", 1)
            i += 1
        elif i + 1 < len(tokens):
            k, v = tok, tokens[i + 1]
            i += 2
        else:
            break
        k, v = k.strip().lower(), v.strip()
        if k == "layer":
            cur["layer"] = _LAYER_ALIAS.get(v, cur["layer"])
        elif k == "category":
            cur["category"] = v
    return cur


def _split_fields(line: str) -> list[str]:
    if "\t" in line:
        return [x.strip() for x in line.split("\t")]
    if "||" in line:
        return [x.strip() for x in line.split("||")]
    return [line.strip()]


def load_file(path: Path) -> tuple[list[LexEntry], list[str]]:
    entries: list[LexEntry] = []
    warns: list[str] = []
    data_lines = 0
    cur = {"layer": "strong", "category": "other"}

    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="gb18030", errors="replace")
    except OSError as exc:
        return [], [f"{path.name}: 读取失败 {exc}"]

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#@"):
            cur = _parse_directives(line, cur)
            continue
        if line.startswith("#"):
            continue
        fields = _split_fields(line)
        word = fields[0].strip()
        if not word or word.startswith("//"):
            continue
        data_lines += 1
        category = fields[1] if len(fields) > 1 and fields[1] else cur["category"]
        note = fields[2] if len(fields) > 2 else ""
        entries.append(LexEntry(word=word, category=category, note=note,
                                layer=cur["layer"], source=path.name))

    if data_lines and not entries:
        warns.append(f"{path.name}: {data_lines} 行数据未解析出词条（检查是否为 tab 分隔）")
    return entries, warns


def load_lexicon(directory: str | Path, extra_files: list[str] | None = None) -> Lexicon:
    d = Path(directory) if directory else None
    lex = Lexicon(version="", files=[])
    if d and d.exists():
        for path in sorted(d.glob("*.txt")):
            if path.name.startswith("_"):
                continue      # 下划线开头是说明文件，不是词表
            entries, warns = load_file(path)
            lex.warnings.extend(warns)
            lex.files.append(path.name)
            lex.entries.extend(entries)
    elif d:
        lex.warnings.append(f"词表目录不存在：{d}")

    # 正式词库通常不便入库，用环境变量挂外部文件（同格式）
    extras = list(extra_files or [])
    env_extra = os.environ.get("LCA_GUARD_EXTRA")
    if env_extra:
        extras += [x for x in env_extra.split(os.pathsep) if x.strip()]
    for f in extras:
        p = Path(f)
        if not p.exists():
            lex.warnings.append(f"外部词表不存在：{p}")
            continue
        entries, warns = load_file(p)
        lex.warnings.extend(warns)
        lex.files.append(p.name)
        lex.entries.extend(entries)

    import hashlib
    sig = "|".join(sorted(lex.files)) + f"|{len(lex.entries)}"
    lex.version = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:10]
    return lex
