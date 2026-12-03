# -*- coding: utf-8 -*-
"""工具桥：MCP / 本地函数 → 模型可调的 OpenAI tools，再把调用结果拼回上下文。

本层不关心工具背后是 MCP 服务还是本地函数，只做三件事：
    1. 把工具描述归一成 `{"type":"function","function":{...}}`（模型侧要的格式）
    2. 按模型给的 name + JSON 参数执行，把结果压成一段文本
    3. 失败也要"成功返回一条文本"——错误信息本身对模型有用，不能吞掉

为什么对 MCP 用鸭子类型而不是硬 import mcpkit：mcpkit 不在 requirements 里，
换台机器没有就整层起不来。这里按属性探测（specs/tools/to_function_schema…），
有就用，没有就当没工具，主流程照跑。
"""
from __future__ import annotations

import inspect
import json
import time
import typing
from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable

from .types import ToolCallRecord

DEFAULT_RESULT_CHARS = 6000


# --------------------------------------------------------------------- 契约
@runtime_checkable
class ToolLike(Protocol):
    """单个工具的最小契约。

    工具箱对 MCP / 本地函数用鸭子类型探测（换台机器没 mcpkit 也能跑），但鸭子类型
    不等于没有形状——这里把"一个工具长什么样"写下来，测试和 MCP 适配器就能
    对着同一份契约写，而不是去猜 ToolBox 内部到底会摸哪个属性。

    四件事：叫什么（name）、给人看什么（description）、给模型看什么（schema）、
    怎么调（invoke(arguments) -> ToolResult）。
    """

    name: str
    description: str

    def schema(self) -> dict: ...

    def invoke(self, arguments: dict) -> "ToolResult": ...


def is_tool(obj: Any) -> bool:
    """结构检查：长得像工具就能塞进 ToolBox，不需要继承任何类。"""
    return isinstance(obj, ToolLike)


# --------------------------------------------------------------------- 结果
@dataclass
class ToolResult:
    ok: bool
    text: str = ""
    error: str = ""

    @property
    def content(self) -> str:
        """回给模型的文本：成功给正文，失败给可读错误（让模型自己决定要不要重试/换工具）。"""
        return self.text if self.ok else f"[工具执行失败] {self.error}"


# --------------------------------------------------------------------- 工具箱
class ToolBox:
    """把外部工具源 + 本地函数统一成一个可枚举、可调用的集合。"""

    def __init__(self, source: Any = None, *,
                 local: dict[str, Callable] | None = None,
                 result_chars: int = DEFAULT_RESULT_CHARS,
                 descriptions: dict[str, str] | None = None):
        self.source = source
        self.local: dict[str, Callable] = dict(local or {})
        self.result_chars = max(200, int(result_chars))
        self.descriptions = dict(descriptions or {})
        self._schemas: list[dict] | None = None

    # ------------------------------------------------------------------ 枚举
    @property
    def available(self) -> bool:
        return bool(self.local or _raw_specs(self.source))

    def schemas(self) -> list[dict]:
        if self._schemas is not None:
            return self._schemas
        out: list[dict] = []
        seen: set[str] = set()
        for name, fn in self.local.items():
            sc = _local_schema(name, fn, self.descriptions.get(name, ""))
            out.append(sc)
            seen.add(name)
        for spec in _raw_specs(self.source):
            sc = _normalize_schema(spec)
            if not sc:
                continue
            nm = sc["function"]["name"]
            if nm in seen:
                continue
            out.append(sc)
            seen.add(nm)
        self._schemas = out
        return out

    def names(self) -> list[str]:
        return [s["function"]["name"] for s in self.schemas()]

    def refresh(self) -> None:
        self._schemas = None

    # ------------------------------------------------------------------ 执行
    def invoke(self, name: str, arguments: dict | str | None, *, round_no: int = 0) -> ToolCallRecord:
        args = _coerce_args(arguments)
        rec = ToolCallRecord(call_id="", name=name, arguments=args,
                             source="local" if name in self.local else "mcp",
                             round=round_no)
        t0 = time.perf_counter()
        try:
            res = self._call(name, args)
        except Exception as e:  # noqa: BLE001
            rec.ok = False
            rec.error = f"{type(e).__name__}: {e}"
            rec.result = ""
        else:
            rec.ok = res.ok
            rec.result = _clip(res.text, self.result_chars)
            rec.error = res.error
        rec.elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return rec

    def _call(self, name: str, args: dict) -> ToolResult:
        fn = self.local.get(name)
        if fn is not None:
            try:
                raw = fn(**args)
            except TypeError:
                # 参数名对不上时退回按位置传，别让一次签名不匹配废掉整个工具
                raw = fn(args)
            return ToolResult(ok=True, text=_stringify(raw))
        if self.source is None:
            return ToolResult(ok=False, error=f"工具 {name} 不存在（当前未接入任何外部工具）")
        return self._call_source(name, args)

    def _call_source(self, name: str, args: dict) -> ToolResult:
        src = self.source
        # _raw_specs 允许 source 是工具列表；那 _call 也必须能从列表里按名字找到工具。
        # 以前"列表能枚举、不能调用"，是同一个契约里的自相矛盾。
        if isinstance(src, (list, tuple)):
            hit = next((s for s in src if getattr(s, "name", "") == name), None)
            if hit is None:
                return ToolResult(ok=False, error=f"工具源里没有 {name}")
            src = hit
        # mcpkit 风格：call_text(tool, arguments) 直接给文本
        for meth in ("call_text", "call", "invoke", "execute", "run_tool"):
            fn = getattr(src, meth, None)
            if not callable(fn):
                continue
            try:
                if meth == "invoke":
                    # 契约里的 invoke 只收 arguments；MCP 风格的 invoke 收 (name, args)。
                    # 两种都支持，先试契约形状，失败再退回旧形状。
                    try:
                        raw = fn(args)
                    except TypeError:
                        raw = _try_call(fn, name, args)
                else:
                    raw = _try_call(fn, name, args)
            except Exception as e:  # noqa: BLE001
                return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")
            return _to_result(raw)
        return ToolResult(ok=False, error=f"工具源不支持调用（缺少 call/call_text 方法）")


# --------------------------------------------------------------------- 规格归一
def _raw_specs(source: Any) -> list[Any]:
    if source is None:
        return []
    if isinstance(source, (list, tuple)):
        return list(source)
    for attr in ("specs", "tools", "tool_specs", "list_tools", "get_tools"):
        v = getattr(source, attr, None)
        if v is None:
            continue
        if callable(v):
            try:
                v = v()
            except Exception:  # noqa: BLE001
                continue
        if isinstance(v, dict):
            return list(v.values())
        if isinstance(v, (list, tuple, set)):
            return list(v)
    # 单个 spec
    if hasattr(source, "to_function_schema") or hasattr(source, "name"):
        return [source]
    return []


def _normalize_schema(spec: Any) -> dict | None:
    if isinstance(spec, dict):
        if "function" in spec and isinstance(spec["function"], dict):
            return {"type": "function", "function": spec["function"]}
        name = spec.get("name") or ""
        if not name:
            return None
        params = (spec.get("parameters") or spec.get("input_schema")
                  or spec.get("inputSchema") or _empty_params())
        return {"type": "function",
                "function": {"name": name,
                             "description": spec.get("description") or "",
                             "parameters": params}}

    to_fn = getattr(spec, "to_function_schema", None)
    if callable(to_fn):
        try:
            got = to_fn()
        except Exception:  # noqa: BLE001
            got = None
        if isinstance(got, dict) and got:
            if "function" in got:
                return {"type": "function", "function": got["function"]}
            if got.get("name"):
                return {"type": "function",
                        "function": {"name": got["name"],
                                     "description": got.get("description") or "",
                                     "parameters": got.get("parameters") or _empty_params()}}

    name = getattr(spec, "name", "") or ""
    if not name:
        return None
    params = _deep_get(spec, ("parameters", "input_schema", "inputSchema", "args"))
    if params is None:
        sc = getattr(spec, "schema", None)
        if callable(sc):
            try:
                sc = sc()
            except Exception:      # noqa: BLE001  工具的 schema() 坏了就按空参处理
                sc = None
        if isinstance(sc, dict):
            params = sc.get("parameters") or sc
    params = params or _empty_params()
    return {"type": "function",
            "function": {"name": name,
                         "description": getattr(spec, "description", "") or "",
                         "parameters": params}}


def _deep_get(obj: Any, names: tuple[str, ...]) -> Any:
    for n in names:
        v = getattr(obj, n, None)
        if v:
            if callable(v):
                try:
                    v = v()
                except Exception:  # noqa: BLE001
                    continue
            if isinstance(v, dict) and "type" in v:
                return v
            if isinstance(v, dict):
                return {"type": "object", "properties": v}
    return None


def _local_schema(name: str, fn: Callable, desc: str = "") -> dict:
    return {"type": "function",
            "function": {"name": name,
                         "description": desc or _docline(fn),
                         "parameters": _params_from_signature(fn)}}


_PY_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean",
             dict: "object", list: "array"}
_TYPE_NAMES = {"int": int, "integer": int, "float": float, "number": float,
               "str": str, "string": str, "bool": bool, "boolean": bool,
               "dict": dict, "object": dict, "list": list, "array": list}


def _params_from_signature(fn: Callable) -> dict:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return _empty_params()
    # 有的模块开了 from __future__ import annotations，注解是字符串，要靠 get_type_hints 还原
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # noqa: BLE001
        hints = {}
    props: dict[str, dict] = {}
    required: list[str] = []
    for pname, p in sig.parameters.items():
        if pname in ("self", "cls") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        props[pname] = _json_schema(hints.get(pname, p.annotation))
        if p.default is inspect.Parameter.empty:
            required.append(pname)
    params = {"type": "object", "properties": props}
    if required:
        params["required"] = required
    return params


def _json_schema(annotation: Any) -> dict:
    if isinstance(annotation, str):
        annotation = _TYPE_NAMES.get(annotation.strip().lower(), str)
    t = _PY_TYPES.get(annotation, "string")
    if t == "array":
        return {"type": "array", "items": {"type": "string"}}
    return {"type": t}


def _docline(fn: Callable) -> str:
    doc = inspect.getdoc(fn) or ""
    return doc.strip().splitlines()[0][:200] if doc.strip() else ""


def _empty_params() -> dict:
    return {"type": "object", "properties": {}}


# --------------------------------------------------------------------- 杂项
def _try_call(fn: Callable, name: str, args: dict) -> Any:
    try:
        return fn(name, args)
    except TypeError:
        return fn(name, **args)


def _coerce_args(arguments: dict | str | None) -> dict:
    if isinstance(arguments, dict):
        return dict(arguments)
    if not arguments:
        return {}
    try:
        got = json.loads(arguments)
        return got if isinstance(got, dict) else {"value": got}
    except (json.JSONDecodeError, TypeError):
        return {"_raw": str(arguments)}


def _stringify(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    for attr in ("text", "content", "data", "output"):
        v = getattr(raw, attr, None)
        if isinstance(v, str):
            return v
    if isinstance(raw, (dict, list)):
        try:
            return json.dumps(raw, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(raw)
    return str(raw)


def _to_result(raw: Any) -> ToolResult:
    """外部工具可能返回 str / dict / 带 ok 字段的对象，统一成 ToolResult。"""
    ok = getattr(raw, "ok", None)
    err = getattr(raw, "error", "") or ""
    if ok is None and isinstance(raw, dict):
        ok = raw.get("ok")
        err = raw.get("error") or err
    text = _stringify(raw)
    if ok is None:
        ok = not bool(err)
    return ToolResult(ok=bool(ok), text=text, error=str(err))


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n…（工具返回过长，已截断 {len(text) - limit} 字）"
