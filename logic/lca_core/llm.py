# -*- coding: utf-8 -*-
"""LLM 访问层：一个 OpenAI 兼容的同步客户端，聊天 + 读图共用。

为什么不用 openai SDK：D:\\Python 里有，但换台机器就没了。httpx 是 langgraph
的既有依赖，用它发 /chat/completions 只有几十行，还能自己控制重试与超时。

失败策略：抛 LLMError，由上层的降级分支决定怎么办（软判定→fail-open 打标记，
图片理解→标记待重试），不在这一层吞异常。
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import time
from typing import Any, Callable, Iterable

import httpx

from .config import ModelConfig
from .trace import span


class LLMError(RuntimeError):
    """模型调用失败（网络、鉴权、返回体异常、JSON 解析失败）。"""

    def __init__(self, message: str, *, status: int | None = None, detail: str = ""):
        super().__init__(message)
        self.status = status
        self.detail = detail


_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)


def strip_code_fence(text: str) -> str:
    m = _FENCE.search(text or "")
    return (m.group(1) if m else (text or "")).strip()


def _mentions_json(messages: list[dict]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, str) and "json" in c.lower():
            return True
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and "json" in str(part.get("text", "")).lower():
                    return True
    return False


def _content_text(content: Any) -> str:
    """content 可能是 str、分段 list，或 None（纯工具调用时）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content
                       if isinstance(p, dict) and p.get("type") == "text")
    return str(content)


def _normalize_tool_call(call: dict, index: int) -> dict:
    """统一成 OpenAI 格式，arguments 一律是 JSON 字符串。

    有些端点会把 arguments 直接给成 dict，回传给下一轮时又会 400，
    所以在入口处就抹平。
    """
    fn = call.get("function") or {}
    args = fn.get("arguments")
    if isinstance(args, (dict, list)):
        args = json.dumps(args, ensure_ascii=False)
    elif args is None:
        args = "{}"
    return {
        "id": call.get("id") or f"call_{index}_{int(time.time() * 1000) % 100000}",
        "type": "function",
        "function": {"name": fn.get("name") or "", "arguments": args or "{}"},
    }


# 允许出现在请求 messages 里的键。DeepSeek 思考模型的 reasoning_content 不能回传：
# 官方要求下一轮不要带上它，而且它一轮几百 token，留在历史里等于每轮都重复付费。
_ALLOWED_MSG_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id", "refusal")


def _sanitize_messages(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        out.append({k: v for k, v in m.items() if k in _ALLOWED_MSG_KEYS})
    return out


def _note_usage(sp, msg: dict, *, retries: int = 0) -> None:
    """把一次调用的 token 账记到 trace 的 span 上。

    字段缺失就不写——trace 里宁可少一行，也不要一堆 `prompt_tokens=None`
    把 `summary()` 的求和逻辑搞脏。
    """
    usage = msg.get("_usage") or {}
    bits: dict[str, Any] = {}
    for key in ("prompt_tokens", "completion_tokens"):
        v = usage.get(key)
        if isinstance(v, int):
            bits[key] = v
    # 思考模型的推理 token 在 completion_tokens_details 里，它同样计费，
    # 不单独记就解释不清"为什么回答 300 字却花了 3000 token"
    detail = usage.get("completion_tokens_details") or {}
    reasoning = detail.get("reasoning_tokens") or usage.get("reasoning_tokens")
    if isinstance(reasoning, int) and reasoning:
        bits["reasoning_tokens"] = reasoning
    if retries:
        bits["retries"] = retries
    bits["chars"] = len(msg.get("content") or "")
    if msg.get("tool_calls"):
        bits["tool_calls"] = len(msg["tool_calls"])
    sp.set(**bits)


def parse_json_loose(text: str) -> Any:
    """从模型输出里抠出第一个完整 JSON 对象/数组。

    模型常见的三种脏输出：带 ```json 围栏、前后带解释、尾随逗号。
    """
    s = strip_code_fence(text)
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = s.find(opener), s.rfind(closer)
        if i >= 0 and j > i:
            chunk = s[i:j + 1]
            try:
                return json.loads(chunk)
            except json.JSONDecodeError:
                fixed = re.sub(r",\s*([}\]])", r"\1", chunk)
                try:
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    continue
    raise LLMError("模型返回不是合法 JSON", detail=(text or "")[:300])


class ChatClient:
    """OpenAI 兼容 /chat/completions 客户端（同步）。"""

    def __init__(self, cfg: ModelConfig, client: httpx.Client | None = None):
        if not cfg.usable:
            raise LLMError("模型配置不完整：需要 api_key / base_url / model")
        # 离线模式：测试时设 LCA_OFFLINE=1，任何"真客户端"都建不出来。
        # 注入的 client（打桩用）不受影响——它不产生网络请求。
        if client is None and env_flag("LCA_OFFLINE"):
            raise LLMError("离线模式（LCA_OFFLINE=1）：禁止创建真实模型客户端，"
                           "测试请注入打桩 client")
        self.cfg = cfg
        self._own_client = client is None
        self._attempts = 0        # 本次 complete 一共发了几个请求（含重试与方言回退）
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(cfg.timeout, connect=15.0),
            headers={"Authorization": f"Bearer {cfg.api_key}",
                     "Content-Type": "application/json"},
            follow_redirects=True,
        )

    # ------------------------------------------------------------------ 底层
    @property
    def url(self) -> str:
        base = self.cfg.base_url.rstrip("/")
        return base + "/chat/completions" if not base.endswith("/chat/completions") else base

    def _post(self, payload: dict) -> dict:
        last: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            self._attempts += 1
            try:
                r = self._client.post(self.url, json=payload)
                if r.status_code == 200:
                    return r.json()
                if r.status_code in (408, 409, 429) or 500 <= r.status_code < 600:
                    last = LLMError(f"HTTP {r.status_code}", status=r.status_code,
                                    detail=r.text[:400])
                else:
                    raise LLMError(f"HTTP {r.status_code}", status=r.status_code,
                                   detail=r.text[:400])
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = LLMError(f"网络异常：{type(e).__name__}: {e}")
            if attempt < self.cfg.max_retries:
                time.sleep(min(8.0, 1.2 * (2 ** attempt)) + random.random() * 0.3)
        raise last or LLMError("未知调用失败")

    def _chat(self, messages: list[dict], *, temperature: float | None,
              max_tokens: int | None, json_mode: bool | None) -> str:
        msg = self.complete(messages, temperature=temperature,
                            max_tokens=max_tokens, json_mode=json_mode)
        return _content_text(msg.get("content"))

    def complete(self, messages: list[dict], *, tools: list[dict] | None = None,
                 tool_choice: str | dict | None = None,
                 temperature: float | None = None, max_tokens: int | None = None,
                 json_mode: bool | None = None,
                 stream_sink: Callable[[str], None] | None = None) -> dict:
        """返回完整 message 对象（含 tool_calls）。带工具调用时 chat() 不够用。

        `stream_sink` 存在且没有工具调用时改走 SSE 流式读取：每收到一段 content
        就回调一次；最终仍返回与非流式相同形状的 message，上层无需分叉。
        """
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": _sanitize_messages(messages),
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            # 思考模式不支持 tool_choice=required/指定函数，只发 auto
            payload["tool_choice"] = tool_choice or "auto"

        want_json = self.cfg.json_mode if json_mode is None else json_mode
        # 带工具时不要强制 json_object：多数端点的 tools 与 response_format 互斥
        if tools:
            want_json = False
        # DeepSeek 等端点的硬要求：开了 response_format=json_object 却没在提示词里
        # 出现 "json" 字样，会直接 400。所以先自查，不满足就不带这个参数。
        if want_json and not _mentions_json(messages):
            want_json = False
        if want_json:
            payload["response_format"] = {"type": "json_object"}

        # ---- 真流式分支：只用于最终答复这类不带工具的短生成 ----
        # 工具调用还需要拼 tool_calls，流式解析复杂度高且收益低，保持非流式。
        if stream_sink is not None and not tools:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
            self._attempts = 0
            with span("complete_stream", "llm", model=self.cfg.model,
                      msgs=len(messages), stream=True) as sp:
                msg = self._send_stream_with_fallback(payload, stream_sink, sp)
                if not msg["content"] and msg.get("_finish") == "length":
                    bigger = min(8192, max(int(payload["max_tokens"]) * 2, 2048))
                    if bigger > int(payload["max_tokens"]):
                        payload["max_tokens"] = bigger
                        msg = self._send_stream_with_fallback(payload, stream_sink, sp)
                if not msg["content"]:
                    raise LLMError(
                        f"模型未返回正文（finish_reason={msg.get('_finish')}）",
                        detail=(msg.get("_reasoning") or "")[:300])
                _note_usage(sp, msg, retries=max(0, self._attempts - 1))
            return msg

        # 一次模型调用就是一个 llm span：耗时、token、重试次数都挂在它上面。
        # 没有激活的 trace 时 `span()` 返回空壳，这里一行判断都不用加。
        self._attempts = 0
        with span("complete", "llm", model=self.cfg.model, msgs=len(messages),
                  tools=len(tools or [])) as sp:
            msg = self._send(payload)

            # 思考模型把推理 token 也算进 max_tokens：预算给小了会只剩 reasoning_content，
            # content 是空的。这种"被截断"要加预算重试一次，而不是把空回答交给上层。
            if not msg["content"] and not msg.get("tool_calls") and msg.get("_finish") == "length":
                bigger = min(8192, max(int(payload["max_tokens"]) * 2, 2048))
                if bigger > int(payload["max_tokens"]):
                    payload["max_tokens"] = bigger
                    msg = self._send(payload)
            if not msg["content"] and not msg.get("tool_calls"):
                raise LLMError(f"模型未返回正文（finish_reason={msg.get('_finish')}）",
                               detail=(msg.get("_reasoning") or "")[:300])
            _note_usage(sp, msg, retries=max(0, self._attempts - 1))
        return msg

    def _send_stream_with_fallback(self, payload: dict, sink,
                                   sp) -> dict:
        """流式请求。不同端点对 stream_options / response_format 的支持不一，
        这里按实际错误逐步剥掉可选参数，不重试业务内容。"""
        try:
            return self._send_stream(payload, sink)
        except LLMError as exc:
            detail = (exc.detail or "").lower()
            if "stream_options" in payload and (
                    "stream_options" in detail or "unsupported parameter" in detail):
                p = dict(payload)
                p.pop("stream_options", None)
                return self._send_stream(p, sink)
            if "response_format" in payload and "json" in detail:
                p = dict(payload)
                p.pop("response_format", None)
                return self._send_stream(p, sink)
            raise

    def _send_stream(self, payload: dict, sink) -> dict:
        last: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            self._attempts += 1
            try:
                with self._client.stream("POST", self.url, json=payload) as r:
                    if r.status_code == 200:
                        return self._parse_sse(r, sink)
                    err = LLMError(f"HTTP {r.status_code}", status=r.status_code,
                                   detail=r.text[:400])
                    if r.status_code in (408, 409, 429) or 500 <= r.status_code < 600:
                        last = err
                    else:
                        raise err
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = LLMError(f"网络异常：{type(e).__name__}: {e}")
            if attempt < self.cfg.max_retries:
                time.sleep(min(8.0, 1.2 * (2 ** attempt)) + random.random() * 0.3)
        raise last or LLMError("未知流式调用失败")

    @staticmethod
    def _parse_sse(response, sink) -> dict:
        """把 OpenAI 兼容的 SSE 增量解析成普通 message。"""
        parts: list[str] = []
        reasoning: list[str] = []
        finish = ""
        usage: dict = {}
        tool_calls: list[dict] = []
        for raw_line in response.iter_lines():
            line = str(raw_line or "").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            choice = choices[0] or {}
            if choice.get("finish_reason"):
                finish = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                parts.append(content)
                try:
                    sink(content)
                except Exception:      # noqa: BLE001  前端断开不该打断模型生成
                    pass
            think = delta.get("reasoning_content")
            if isinstance(think, str) and think:
                reasoning.append(think)
            for call in (delta.get("tool_calls") or []):
                tool_calls.append(_normalize_tool_call(call, len(tool_calls)))
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(parts),
            "tool_calls": tool_calls,
            "_finish": finish,
            "_usage": usage,
        }
        if reasoning:
            msg["_reasoning"] = "".join(reasoning)
        return msg

    def _send(self, payload: dict) -> dict:
        """发一次请求并解析出 message。只处理端点方言差异，不做业务判断。"""
        try:
            data = self._post(payload)
        except LLMError as exc:
            detail = (exc.detail or "").lower()
            if exc.status == 400 and "response_format" in payload and "json" in detail:
                # 方言差异：有的端点不认 response_format
                payload.pop("response_format", None)
                data = self._post(payload)
            elif exc.status == 400 and "tool_choice" in detail and "tool_choice" in payload:
                # 思考模式不接受指定 tool_choice，退回 auto
                payload["tool_choice"] = "auto"
                data = self._post(payload)
            else:
                raise
        try:
            choice = data["choices"][0]
            raw = dict(choice["message"])
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"返回体结构异常：{e}", detail=json.dumps(data, ensure_ascii=False)[:400])

        msg: dict[str, Any] = {"role": raw.get("role") or "assistant",
                               "content": _content_text(raw.get("content"))}
        calls = raw.get("tool_calls")
        if calls:
            msg["tool_calls"] = [_normalize_tool_call(c, i) for i, c in enumerate(calls)]
        if raw.get("reasoning_content"):
            msg["_reasoning"] = raw["reasoning_content"]
        msg["_finish"] = choice.get("finish_reason") or ""
        msg["_usage"] = data.get("usage") or {}
        return msg

    # ------------------------------------------------------------------ 对外
    def chat(self, messages: list[dict], *, temperature: float | None = None,
             max_tokens: int | None = None, json_mode: bool | None = None) -> str:
        return self._chat(messages, temperature=temperature,
                          max_tokens=max_tokens, json_mode=json_mode)

    def chat_json(self, messages: list[dict], *, temperature: float | None = None,
                  max_tokens: int | None = None) -> Any:
        text = self._chat(messages, temperature=temperature,
                          max_tokens=max_tokens, json_mode=True)
        return parse_json_loose(text)

    def vision(self, prompt: str, images: Iterable[tuple[bytes, str]],
               *, max_tokens: int | None = None) -> str:
        """images: [(原始字节, mime)]，按顺序编码成 data URI。"""
        content: list[dict] = [{"type": "text", "text": prompt}]
        for raw, mime in images:
            mime = (mime or "image/png").lower()
            b64 = base64.b64encode(raw).decode("ascii")
            content.append({"type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"}})
        msg = [{"role": "user", "content": content}]
        # 读图不强制 json_object：部分视觉端点不支持该参数，靠提示词约束 + 宽松解析
        return self._chat(msg, temperature=0.0, max_tokens=max_tokens, json_mode=False)

    def vision_json(self, prompt: str, images: Iterable[tuple[bytes, str]],
                    *, max_tokens: int | None = None) -> Any:
        return parse_json_loose(self.vision(prompt, images, max_tokens=max_tokens))

    def close(self) -> None:
        if self._own_client:
            self._client.close()

    def __enter__(self) -> "ChatClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def detect_mime(raw: bytes, fallback: str = "image/png") -> str:
    """按 magic bytes 猜图片 mime，避免让调用方传错。"""
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw[:2] == b"BM":
        return "image/bmp"
    return fallback


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on", "y")
