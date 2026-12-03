"""JSON-RPC 传输层：Streamable HTTP 与 stdio 两种实现。

只依赖标准库。上层（MCPClient）只调用 rpc(method, params)，不关心底层是 HTTP 还是子进程。

关于 Streamable HTTP：
  - 请求 POST 到同一个 endpoint，请求头带 Accept: application/json, text/event-stream
  - 响应可能是 application/json，也可能是一段 SSE（data: {...}），两种都要能解析
  - 服务端首次响应会带 Mcp-Session-Id，后续请求必须原样回传
  - 通知类消息（notifications/initialized）没有 id，服务端通常返回 202 空体
"""

import json
import logging
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

from .errors import MCPAuthError, MCPProtocolError, MCPTransportError

DEFAULT_PROTOCOL_VERSION = "2025-06-18"


class BaseTransport:
    """传输层接口。"""

    def rpc(self, method, params=None, *, notify=False, timeout=None, extra_headers=None):
        raise NotImplementedError

    def close(self):
        pass

    # 供上层复用：把 HTTP 状态码翻成异常
    @staticmethod
    def _raise_for_status(status, body, headers=None):
        snippet = re.sub(r"\s+", " ", (body or ""))[:300]
        if status in (401, 403):
            raise MCPAuthError(
                "鉴权失败（HTTP %s）：令牌缺失、过期或未开通该服务" % status,
                detail=snippet, status=status,
            )
        if status == 429:
            raise MCPTransportError("触发限流（HTTP 429），请降低频率或提高配额", detail=snippet, status=status)
        if status >= 500:
            raise MCPTransportError("服务端错误（HTTP %s）" % status, detail=snippet, status=status)
        if status >= 400:
            raise MCPProtocolError("请求被拒绝（HTTP %s）" % status, detail=snippet, status=status)


class HttpTransport(BaseTransport):
    """Streamable HTTP 传输。"""

    RETRY_STATUS = {500, 502, 503, 504}

    def __init__(self, url, headers=None, *, timeout=60, retries=2, user_agent="mcpkit/1.0",
                 protocol_version=DEFAULT_PROTOCOL_VERSION, debug=False):
        self.url = url
        self.headers = dict(headers or {})
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.user_agent = user_agent
        self.protocol_version = protocol_version
        self.session_id = None
        self.debug = debug
        self._id = 0
        self._lock = threading.Lock()

    # -- 组装请求 ----------------------------------------------------------
    def _next_id(self):
        with self._lock:
            self._id += 1
            return self._id

    def _build_headers(self, extra=None):
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": self.user_agent,
            "MCP-Protocol-Version": self.protocol_version,
        }
        h.update(self.headers)
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        if extra:
            h.update(extra)
        return h

    def _post_once(self, payload, timeout, extra_headers):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url, data=data, headers=self._build_headers(extra_headers), method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read().decode("utf-8", "replace")
                headers = {k.lower(): v for k, v in resp.getheaders()}
                status = resp.status
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            headers = {k.lower(): v for k, v in e.headers.items()}
            status = e.code
        except urllib.error.URLError as e:
            raise MCPTransportError("网络不可达：%s" % e.reason, detail=str(e))
        except TimeoutError:
            raise MCPTransportError("请求超时（%ss）" % timeout)
        except OSError as e:  # 连接被重置等
            raise MCPTransportError("连接失败：%s" % e)
        return status, headers, body, int((time.time() - t0) * 1000)

    # -- 对外 ---------------------------------------------------------------
    def rpc(self, method, params=None, *, notify=False, timeout=None, extra_headers=None):
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        rid = None
        if not notify:
            rid = self._next_id()
            payload["id"] = rid

        attempt = 0
        while True:
            try:
                status, headers, body, ms = self._post_once(payload, timeout or self.timeout, extra_headers)
                if status in self.RETRY_STATUS and attempt < self.retries:
                    attempt += 1
                    time.sleep(0.4 * (2 ** (attempt - 1)))
                    continue
                self._raise_for_status(status, body, headers)
                if headers.get("mcp-session-id"):
                    self.session_id = headers["mcp-session-id"]
                if self.debug:
                    msg = "[mcpkit] %s HTTP %s %dms" % (method, status, ms)
                    if logging.getLogger("lca").handlers:
                        logging.getLogger("lca.mcpkit").debug(msg)
                    else:
                        print(msg)
                if notify:
                    return None
                return self._parse(body, headers, rid)
            except MCPTransportError:
                if attempt < self.retries:
                    attempt += 1
                    time.sleep(0.4 * (2 ** (attempt - 1)))
                    continue
                raise

    @staticmethod
    def _parse(body, headers, rid):
        ctype = (headers.get("content-type") or "").lower()
        if "text/event-stream" in ctype:
            for block in re.split(r"\r?\n\r?\n", body or ""):
                data = [line[5:].lstrip() for line in block.splitlines() if line.startswith("data:")]
                if not data:
                    continue
                try:
                    msg = json.loads("\n".join(data))
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and msg.get("id") == rid:
                    return msg
            raise MCPProtocolError("SSE 响应中没有匹配的 JSON-RPC 回包", detail=(body or "")[:300])
        if not (body or "").strip():
            return None
        try:
            msg = json.loads(body)
        except json.JSONDecodeError:
            raise MCPProtocolError("响应不是合法 JSON", detail=body[:300])
        if isinstance(msg, list):  # 批量响应
            for m in msg:
                if isinstance(m, dict) and m.get("id") == rid:
                    return m
            return msg[0] if msg else None
        return msg


class StdioTransport(BaseTransport):
    """stdio 传输：把 MCP 服务作为子进程拉起，按行收发 JSON-RPC。"""

    def __init__(self, command, args=None, env=None, *, cwd=None, timeout=60,
                 protocol_version=DEFAULT_PROTOCOL_VERSION, debug=False):
        self.timeout = timeout
        self.protocol_version = protocol_version
        self.debug = debug
        self.session_id = None
        self._id = 0
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()   # 单管道必须串行收发，否则并发调用会串话
        self._stderr_tail = []

        full_env = dict(os.environ)
        full_env.update({k: str(v) for k, v in (env or {}).items()})
        try:
            self.proc = subprocess.Popen(
                [command] + list(args or []),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=full_env, cwd=cwd, text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except FileNotFoundError:
            raise MCPTransportError("找不到可执行文件：%s（stdio 型 MCP 需要 Node.js / npx）" % command)
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        try:
            for line in self.proc.stderr:
                self._stderr_tail.append(line.rstrip())
                if len(self._stderr_tail) > 100:
                    self._stderr_tail.pop(0)
        except Exception:
            pass

    def _next_id(self):
        with self._lock:
            self._id += 1
            return self._id

    def rpc(self, method, params=None, *, notify=False, timeout=None, extra_headers=None):
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        if not notify:
            payload["id"] = self._next_id()

        with self._io_lock:
            return self._send_and_read(payload, notify, timeout)

    def _send_and_read(self, payload, notify, timeout):
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            raise MCPTransportError("MCP 子进程已退出", detail="\n".join(self._stderr_tail[-5:]))

        if notify:
            return None

        deadline = time.time() + (timeout or self.timeout)
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                if self.proc.poll() is not None:
                    raise MCPTransportError("MCP 子进程提前退出", detail="\n".join(self._stderr_tail[-5:]))
                continue
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue  # 有些服务会往 stdout 打日志
            if isinstance(msg, dict) and msg.get("id") == payload["id"]:
                return msg
        raise MCPTransportError("stdio 响应超时（%ss）" % (timeout or self.timeout))

    def close(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
