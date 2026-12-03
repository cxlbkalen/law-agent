# -*- coding: utf-8 -*-
"""本地网页聊天入口（FastAPI + uvicorn）。

    python web_app.py            # 真实模式，调 DeepSeek，会花钱
    python web_app.py --demo     # 演示模式，假模型 + 假检索，零成本秒回
    python web_app.py --no-browser --port 9000

双击启动请用桌面的 `法律咨询-真实模式.bat`；它会拉起本服务并打开浏览器。

流式输出：最终答复走 SSE（/api/stream）。规划、检索、子任务仍然是同步的，
但 synthesize 阶段会逐段把模型输出推到页面，用户能立刻看到字开始蹦出来。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import socket
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)

from lca_core import log as LOG_MOD

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
INDEX_FILE = WEB_DIR / "index.html"
LOG = LOG_MOD.get_logger("web")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


class AppState:
    """服务进程内的共享状态。agent 只建一次，检索索引也只加载一次。"""

    def __init__(self, mode: str):
        self.mode = mode                    # "demo" | "live"
        self.agent = None
        self.ready = False
        self.init_error = ""
        self.started = time.perf_counter()
        self.chat_lock = threading.Lock()   # 一轮里会写 memory 文件，串行最稳
        self.model = ""
        self.retrieval = {}
        self.warmup_started = False

    def warmup(self) -> None:
        if self.warmup_started:
            return
        self.warmup_started = True
        try:
            if self.mode == "demo":
                from orchestration.demo import demo_deps
                from orchestration.graph import LegalAgent
                self.agent = LegalAgent(deps=demo_deps(debate=True))
                self.model = "demo-fake-model"
                self.retrieval = {"available": True, "demo": True}
            else:
                from lca_core.config import build_settings
                from orchestration.graph import LegalAgent
                settings = build_settings()
                if not settings.chat.usable:
                    raise RuntimeError(
                        "logic/.env 缺少可用的模型配置（OPENAI_API_KEY / BASE_URL / MODEL_NAME）")
                self.agent = LegalAgent(settings=settings)
                self.model = settings.chat.model
                # 检索索引与"全国法"向量掩码在这里预热。
                # 不做的话，首个真实请求要现场加载 900MB 索引并花约 4s 构造掩码；
                # 现在这笔开销发生在后台线程，页面 ready 之前用户只看到初始化中。
                try:
                    retriever = getattr(self.agent.deps, "retriever", None)
                    warm = getattr(retriever, "warmup", None)
                    if callable(warm):
                        warm()
                except Exception:                 # noqa: BLE001  预热失败不阻断启动
                    pass
                try:
                    self.retrieval = self.agent.stats().get("retrieval") or {}
                except Exception:
                    self.retrieval = {}
            self.ready = True
        except Exception as exc:                    # noqa: BLE001  启动失败也要能自查
            self.init_error = f"{type(exc).__name__}: {exc}"
            LOG_MOD.event(LOG, LOG_MOD.ERROR, "server.warmup_failed",
                          self.init_error, exc_info=True, mode=self.mode)

    def status(self) -> dict:
        return {
            "ready": self.ready,
            "mode": self.mode,
            "model": self.model,
            "retrieval": self.retrieval,
            "init_error": self.init_error,
            "uptime_s": round(time.perf_counter() - self.started, 1),
            "busy": self.chat_lock.locked(),
            "sse": True,               # 前端据此识别旧服务进程
        }


STATE: AppState | None = None


# --------------------------------------------------------------- 会话存档只读
# 网页重启后界面空白、模型却记得上文——因为记忆在磁盘上（.data/memory/<key>/turns.jsonl），
# 而界面只从 sessionStorage 恢复。这两个函数就是补上"从磁盘读回来"这一段。
# 全部只读：不调用 MemoryStore 的写方法，也不走模型，读文件失败一律当空处理。
def _memory_root() -> Path:
    """会话存档根目录。优先用当前 agent 的真实配置（可能被 LCA_MEMORY_DIR 覆盖）。"""
    try:
        return Path(STATE.agent.deps.settings.memory_dir)   # type: ignore[union-attr]
    except Exception:                                       # noqa: BLE001
        try:
            from lca_core.config import get_settings
            return Path(get_settings().memory_dir)
        except Exception:                                   # noqa: BLE001
            return ROOT / ".data" / "memory"


def _session_key(session_id: str) -> str:
    """和 MemoryStore.key 同一套规则，保证"网页传的 session"能对上"磁盘目录名"。"""
    from agent_context.memory import MemoryStore
    return MemoryStore.key(session_id or "default")


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:                                       # noqa: BLE001
        return {}


def _clean_question(q: str) -> str:
    """去掉输入层加的块标题（【用户输入】等），只留用户自己写的那句话。

    存档里存的是"处理后的提问"，直接回显会把【用户输入】也画到气泡里。
    """
    s = (q or "").strip()
    lines = s.splitlines()
    while lines:
        head = lines[0].strip()
        if head.startswith("【") and head.endswith("】"):
            lines.pop(0)
            continue
        break
    out = "\n".join(lines).strip()
    return out or s[:120]


def _first_question(path: Path) -> str:
    """只读文件第一行：为了一条预览不值得把整个 turns.jsonl 读进来。"""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            line = f.readline()
        rec = json.loads(line)
        return _clean_question(str(rec.get("question") or ""))
    except Exception:                                       # noqa: BLE001
        return ""


def _list_sessions(limit: int = 30) -> list[dict]:
    root = _memory_root()
    if not root.exists():
        return []
    out: list[dict] = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        turns_path = d / "turns.jsonl"
        if not turns_path.exists():
            continue
        meta = _read_json(d / "meta.json")
        try:
            mtime = float(turns_path.stat().st_mtime)
        except OSError:
            mtime = 0.0
        out.append({
            "session_id": str(meta.get("session_id") or d.name),
            "key": d.name,
            "turns": int(meta.get("turns") or 0),
            # meta 可能缺失（手工拷进来的目录），用文件时间兜底，别让列表显示空时间
            "updated_at": str(meta.get("updated_at") or _iso_ts(mtime)),
            "updated_ts": mtime,
            "preview": _first_question(turns_path)[:60],
        })
    # 按"最后写入时间"排，最近聊过的在最上面；mtime 比 meta 里的字符串可靠
    out.sort(key=lambda x: (x["updated_ts"], x["updated_at"]), reverse=True)
    return out[:max(1, limit)]


def _read_history(session_id: str, limit: int = 20) -> dict:
    key = _session_key(session_id)
    src = _resolve_session_dir(session_id)
    if src is None:
        return {"session_id": key, "turns": [], "total": 0,
                "dir": str(_memory_root() / key)}
    path = src / "turns.jsonl"
    if not path.exists():
        return {"session_id": key, "turns": [], "total": 0, "dir": str(src)}
    try:
        lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace")
                 .splitlines() if ln.strip()]
    except OSError as exc:
        return {"error": f"读取会话失败：{exc}", "session_id": key, "turns": [], "total": 0}
    turns: list[dict] = []
    for ln in lines[-max(1, limit):]:
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        turns.append({
            "turn_id": str(r.get("turn_id") or ""),
            "ts": _iso_ts(r.get("ts")),
            "question": _clean_question(str(r.get("question") or "")),
            "answer": str(r.get("answer") or ""),
            "flags": list(r.get("flags") or [])[:8],
        })
    return {"session_id": key, "turns": turns, "total": len(lines),
            "dir": str(path.parent)}


def _iso_ts(value) -> str:
    """存档里的 ts 是 time.time() 的浮点秒，转成人能看的时间。

    不交给前端做：前端一旦同时要处理"浮点秒"和"ISO 字符串"两种格式，
    迟早会出现 1970 年或者 NaN。
    """
    if value in (None, ""):
        return ""
    try:
        sec = float(value)
    except (TypeError, ValueError):
        return str(value)
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(sec))
    except (OverflowError, OSError, ValueError):
        return ""


def _log(msg: str) -> None:
    """兼容旧调用：统一走结构化 logger，不再自己拼时间戳写文件。"""
    LOG_MOD.event(LOG, LOG_MOD.INFO, "web.message", msg)


def _resolve_session_dir(session_id: str) -> Path | None:
    """把 session 参数解析成"根目录下面那一层"的真实目录，找不到返回 None。

    先按 MemoryStore.key 归一化（正常路径都走这条）；失败再认一次原样名字——
    `key()` 会 strip 掉首尾的 `._`，所以手工拷进来的 `_xxx` 目录用它自己的名字
    反而是找不到的。原样名字只在"不含分隔符、不含 ..、父目录就是根"时才接受，
    归一化这道防线不放松。
    """
    root = _memory_root()
    cand = root / _session_key(session_id)
    if cand.is_dir():
        return cand
    raw = (session_id or "").strip()
    if not raw or raw != Path(raw).name or ".." in raw:
        return None
    alt = root / raw
    try:
        if alt.is_dir() and alt.parent.resolve() == root.resolve():
            return alt
    except OSError:
        return None
    return None


def _delete_session(session_id: str) -> tuple[bool, str]:
    """**永久删除**会话目录（`shutil.rmtree`，不进回收站）。

    这是本服务唯一不可逆的操作，所以路径判断必须比读接口更严：
    只接受“解析出来的目录正好位于存档根目录下一层”这一种情况，
    `..`、嵌套路径、根目录本身都被挡掉。另外正在回答时拒绝——
    那种时候 `turns.jsonl` 正在被追加，删到一半会留下坏文件。

    删完还要清进程内缓存（`MemoryStore.forget_cached`），否则同一进程里
    模型仍然读得到这段已经不存在的对话。
    """
    src = _resolve_session_dir(session_id)
    if src is None:
        return False, "会话不存在"
    if STATE is not None and STATE.chat_lock.locked():
        return False, "正在处理问答，请等这一轮结束后再删"
    root = _memory_root()
    try:
        if src.resolve() == root.resolve() or src.resolve().parent != root.resolve():
            return False, "路径不合法"
    except OSError:
        return False, "路径不合法"
    try:
        shutil.rmtree(src)
    except OSError as exc:
        return False, f"删除失败：{exc}"
    _forget_cached(session_id)
    _purge_relations(session_id)
    return True, str(src)


def _forget_cached(session_id: str) -> None:
    """删完文件顺手清内存缓存；拿不到 store 就算了，下次重启也会清。"""
    try:
        store = getattr(getattr(STATE.agent.deps, "context", None), "store", None)
        fn = getattr(store, "forget_cached", None)
        if callable(fn):
            fn(session_id)
    except Exception:                                       # noqa: BLE001
        pass


def _purge_relations(session_id: str) -> None:
    """关系库里的原文与摘要也要一起删。

    读路径以关系库为主（见 `agent_context/relations.py`），只删目录的话，
    下一次 `load_turns` 会把刚"永久删掉"的对话从库里读回来——那就成了假动作。
    """
    from agent_context.memory import MemoryStore
    store = None
    try:
        store = getattr(getattr(STATE.agent.deps, "context", None), "store", None)
    except Exception:                                       # noqa: BLE001
        store = None
    try:
        (store or MemoryStore(_memory_root())).purge(session_id)
    except Exception:                                       # noqa: BLE001
        pass


def _int_arg(q: dict, name: str, default: int, lo: int, hi: int) -> int:
    """查询串里的整数参数：非法值一律退回默认，别把 500 抛给前端。"""
    return _clamp_int((q.get(name) or [default])[0], default, lo, hi)


def _clamp_int(value, default: int, lo: int, hi: int) -> int:
    """FastAPI 路由里的整型查询参数同样按旧口径兜底，避免 422 破坏前端。"""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


# ------------------------------------------------------------------ FastAPI
def _state() -> AppState:
    return STATE or AppState("demo")


@asynccontextmanager
async def lifespan(application: FastAPI):
    """服务启动时在后台预热；agent 只建一次，索引也只加载一次。"""
    global STATE
    args = getattr(application.state, "cli_args", None)
    if STATE is None:
        STATE = AppState("demo" if getattr(args, "demo", False) else "live")
    if not STATE.warmup_started:
        threading.Thread(target=STATE.warmup, name="lca-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="法律咨询 Agent Web",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=lifespan,
)


@app.middleware("http")
async def _access_log(request: Request, call_next):
    """结构化 access log：只记路径，不记 query（里面可能有用户问题文本）。"""
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        level = LOG_MOD.WARNING if status >= 500 else LOG_MOD.INFO
        try:
            client = request.client.host if request.client else ""
        except Exception:                           # noqa: BLE001
            client = ""
        LOG_MOD.event(LOG, level, "http.access",
                      f"{request.method} {request.url.path}",
                      status=status, client=client,
                      ms=int((time.perf_counter() - started) * 1000),
                      trace_id=getattr(request.state, "trace_id", ""),
                      turn_id=getattr(request.state, "turn_id", ""))


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    """兜底 500 也带 trace_id，避免前端拿到一个查不出原因的裸错误。"""
    trid = getattr(request.state, "trace_id", "")
    tid = getattr(request.state, "turn_id", "")
    LOG_MOD.event(LOG, LOG_MOD.ERROR, "http.error",
                  f"{type(exc).__name__}: {exc}", exc_info=True,
                  trace_id=trid, turn_id=tid, path=request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": f"{type(exc).__name__}: {exc}", "trace_id": trid},
    )


def _new_ids() -> tuple[str, str]:
    return ("t_" + uuid.uuid4().hex[:12], "tr_" + uuid.uuid4().hex[:16])


async def _json_body(request: Request) -> dict:
    """宽松解析 JSON：非法体/超长体都当空字典，和旧 _body() 行为一致。"""
    try:
        if int(request.headers.get("content-length") or 0) > 1_000_000:
            return {}
        data = await request.json()
    except Exception:                               # noqa: BLE001
        return {}
    return data if isinstance(data, dict) else {}


def _payload_of(out, elapsed_ms: int) -> dict:
    """把 FlowOutput 转成网页统一 payload；普通 POST 与 SSE 共用。"""
    payload = {
        "ok": out.ok,
        "answer": out.answer or "（本轮没有产出答复）",
        "session_id": out.session_id,
        "turn_id": out.turn_id,
        "trace_id": out.trace_id,
        "blocked": out.blocked,
        "flags": list(out.flags or []),
        "errors": list(out.errors or []),
        "unfinished": [t.id for t in out.unfinished],
        "plan": [{"id": t.id, "goal": t.goal, "status": t.status}
                 for t in out.plan],
        "stats": out.stats.to_dict(),
        "elapsed_ms": elapsed_ms,
        "timeline": list(out.trace or []),
    }
    try:
        from lca_core import trace as T
        tr = T.trace_of(out.trace_id)
        if tr is not None:
            s = tr.summary() or {}
            llm = s.get("llm") or {}
            rag = s.get("retrieval") or {}
            payload["trace"] = {
                "llm_calls": int(llm.get("calls") or 0),
                "prompt_tokens": int(llm.get("prompt_tokens") or 0),
                "completion_tokens": int(llm.get("completion_tokens") or 0),
                "reasoning_tokens": int(llm.get("reasoning_tokens") or 0),
                "rag_calls": int(rag.get("calls") or 0),
                "rag_hits": int(rag.get("hits") or 0),
                "exists": True,
            }
    except Exception:                               # noqa: BLE001  统计不能影响答复
        pass
    return payload


def _run_agent(st: AppState, text: str, session: str, tid: str, trid: str,
               stream_sink=None):
    """串行锁里跑 Agent；放到线程池执行，避免阻塞 FastAPI 的事件循环。"""
    with st.chat_lock:
        return st.agent.run(text, session_id=session, turn_id=tid,
                            trace_id=trid, stream_sink=stream_sink)


# ---------------------------------------------------------------------- 路由
@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
async def index():
    if not INDEX_FILE.exists():
        return PlainTextResponse("缺少 web/index.html", status_code=500)
    return FileResponse(INDEX_FILE, media_type="text/html; charset=utf-8",
                        headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204, media_type="image/x-icon")


@app.get("/api/status")
async def api_status():
    return _state().status()


@app.get("/api/sessions")
async def api_sessions(limit: str = "30", session: str = ""):
    return {"sessions": _list_sessions(_clamp_int(limit, 30, 1, 100)),
            "current": session}


@app.get("/api/history")
async def api_history(session: str = "", limit: str = "20"):
    sid = (session or "").strip()
    if not sid:
        return JSONResponse(status_code=400, content={"error": "缺少 session 参数"})
    return _read_history(sid, _clamp_int(limit, 20, 1, 100))


@app.get("/api/trace")
async def api_trace(trace_id: str = ""):
    tid = (trace_id or "").strip()
    if not tid:
        return JSONResponse(status_code=400, content={"error": "缺少 trace_id"})
    try:
        from lca_core import trace as T
        # 内存注册表重启即空；磁盘上的 JSONL 才是真相源
        tr = T.trace_of(tid) or T.load_trace(tid)
        if tr is None:
            return JSONResponse(status_code=404,
                                content={"error": "trace 不存在或已被清理"})
        return {"trace_id": tid, "tree": tr.tree(), "summary": tr.summary(),
                "saved_path": getattr(tr, "saved_path", "")}
    except Exception as exc:                        # noqa: BLE001
        return JSONResponse(
            status_code=500,
            content={"error": f"{type(exc).__name__}: {exc}"},
        )


@app.get("/api/stream")
async def api_stream(request: Request, text: str = "", session_id: str = ""):
    """SSE：后台线程跑 Agent，最终答复阶段逐段推送。"""
    st = STATE
    if st is None or not st.ready:
        return JSONResponse(status_code=503,
                            content={"error": st.init_error or "服务还在初始化，请稍候"})
    text = (text or "").strip()
    session = (session_id or "").strip() or ("web-" + uuid.uuid4().hex[:8])
    if not text:
        return JSONResponse(status_code=400, content={"error": "问题不能为空"})
    if len(text) > 20000:
        return JSONResponse(status_code=400,
                            content={"error": "问题太长（上限 2 万字）"})

    tid, trid = _new_ids()
    # 先写进 request.state：这条请求的 access log、异常 500 都带得上
    request.state.trace_id = trid
    request.state.turn_id = tid
    LOG_MOD.event(LOG, LOG_MOD.INFO, "turn.start", "SSE 提问",
                  session=session, turn_id=tid, trace_id=trid,
                  chars=len(text), stream=True)

    loop = asyncio.get_running_loop()
    events: asyncio.Queue[tuple[str, dict]] = asyncio.Queue()

    def put(event: str, data: dict) -> None:
        try:
            loop.call_soon_threadsafe(events.put_nowait, (event, data))
        except RuntimeError:                        # 事件循环已关，客户端早走了
            pass

    def sink(chunk: str) -> None:
        if chunk:
            put("delta", {"text": chunk})

    def work() -> None:
        t0 = time.perf_counter()
        try:
            out = _run_agent(st, text, session, tid, trid, sink)
            elapsed = int((time.perf_counter() - t0) * 1000)
            LOG_MOD.event(LOG, LOG_MOD.INFO, "turn.done", "SSE 完成",
                          session=session, turn_id=tid, trace_id=trid,
                          ms=elapsed, answer_chars=len(out.answer or ""),
                          flags=list(out.flags or []))
            put("done", _payload_of(out, elapsed))
        except Exception as exc:                    # noqa: BLE001
            LOG_MOD.event(LOG, LOG_MOD.ERROR, "turn.error",
                          f"{type(exc).__name__}: {exc}", exc_info=True,
                          session=session, turn_id=tid, trace_id=trid)
            put("failed", {"error": f"{type(exc).__name__}: {exc}",
                           "trace_id": trid})

    threading.Thread(target=work, daemon=True, name="sse-agent").start()

    def frame(event: str, data: dict) -> bytes:
        raw = json.dumps(data, ensure_ascii=False)
        return f"event: {event}\ndata: {raw}\n\n".encode("utf-8")

    async def generate():
        yield frame("status",
                    {"text": "排队中" if st.chat_lock.locked() else "思考中"})
        while True:
            if await request.is_disconnected():
                break
            try:
                event, data = await asyncio.wait_for(events.get(), timeout=15)
            except asyncio.TimeoutError:
                yield frame("ping", {"t": int(time.time())})
                continue
            yield frame(event, data)
            if event in ("done", "failed"):
                break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/new")
async def api_new():
    return {"session_id": "web-" + uuid.uuid4().hex[:8]}


@app.post("/api/session/delete")
async def api_session_delete(request: Request):
    sid = str((await _json_body(request)).get("session") or "").strip()
    if not sid:
        return JSONResponse(status_code=400, content={"error": "缺少 session 参数"})
    ok, msg = _delete_session(sid)
    if ok:
        _log(f"永久删除会话 session={sid} -> {msg}")
        return {"ok": True, "session": Path(msg).name,
                "path": msg, "permanent": True}
    return JSONResponse(status_code=409 if "正在处理" in msg else 400,
                        content={"ok": False, "error": msg})


@app.post("/api/chat")
async def api_chat(request: Request):
    st = STATE
    if st is None or not st.ready:
        return JSONResponse(status_code=503,
                            content={"error": st.init_error or "服务还在初始化，请稍候"})
    body = await _json_body(request)
    text = str(body.get("text") or "").strip()
    if not text:
        return JSONResponse(status_code=400, content={"error": "问题不能为空"})
    if len(text) > 20000:
        return JSONResponse(status_code=400,
                            content={"error": "问题太长（上限 2 万字）"})
    session = str(body.get("session_id") or "").strip() or ("web-" + uuid.uuid4().hex[:8])

    tid, trid = _new_ids()
    request.state.trace_id = trid
    request.state.turn_id = tid
    LOG_MOD.event(LOG, LOG_MOD.INFO, "turn.start", "提问",
                  session=session, turn_id=tid, trace_id=trid,
                  chars=len(text), stream=False)
    t0 = time.perf_counter()
    try:
        out = await asyncio.to_thread(_run_agent, st, text, session, tid, trid)
    except Exception as exc:                        # noqa: BLE001  单轮失败不能拖垮服务
        LOG_MOD.event(LOG, LOG_MOD.ERROR, "turn.error",
                      f"{type(exc).__name__}: {exc}", exc_info=True,
                      session=session, turn_id=tid, trace_id=trid)
        return JSONResponse(
            status_code=500,
            content={"error": f"{type(exc).__name__}: {exc}", "trace_id": trid},
        )
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    LOG_MOD.event(LOG, LOG_MOD.INFO, "turn.done", "完成",
                  session=session, turn_id=tid, trace_id=trid,
                  ms=elapsed_ms, answer_chars=len(out.answer or ""),
                  flags=list(out.flags or []))
    return _payload_of(out, elapsed_ms)


# ---------------------------------------------------------------------- 启动
def _free_socket(host: str, start: int, tries: int = 12) -> tuple[socket.socket, int]:
    last = None
    for port in range(start, start + tries):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            s.listen(128)
            return s, port
        except OSError as exc:
            last = exc
            s.close()
    raise RuntimeError(f"端口 {start}-{start + tries - 1} 都被占用：{last}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="法律咨询 Agent 本地网页入口（FastAPI）")
    ap.add_argument("--demo", action="store_true",
                    help="离线演示：假模型 + 假检索，零成本、秒回")
    ap.add_argument("--port", type=int, default=8765, help="端口，默认 8765")
    ap.add_argument("--host", default="127.0.0.1",
                    help="监听地址，默认只监听本机（不要改成 0.0.0.0）")
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = ap.parse_args(argv)

    global STATE
    STATE = AppState("demo" if args.demo else "live")
    app.state.cli_args = args

    try:
        sock, port = _free_socket(args.host, args.port)
    except RuntimeError as exc:
        LOG_MOD.event(LOG, LOG_MOD.ERROR, "server.bind_failed", str(exc),
                      exc_info=True)
        print(exc)
        return 2

    url = f"http://{args.host}:{port}/"
    import os as _os
    url_file = ROOT / ".data" / "web_url.txt"
    pid_file = ROOT / ".data" / "web_pid.txt"
    for p, content in ((url_file, url), (pid_file, str(_os.getpid()))):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        except OSError:
            pass

    print("=" * 66, flush=True)
    print(f" 法律咨询 Agent  ·  {'演示模式（零成本）' if args.demo else '真实模式（会调用 DeepSeek）'}")
    print(f" 打开：{url}")
    print(" 依赖正在后台加载，页面会显示进度；关闭本窗口即停止服务。")
    print("=" * 66, flush=True)
    LOG_MOD.event(LOG, LOG_MOD.INFO, "server.start", "服务启动",
                  mode=STATE.mode, url=url, framework="fastapi")

    if not args.no_browser:
        # Python 的 webbrowser.open 在部分 Windows 环境会静默失败。
        # bat 启动器改用 start 命令打开，更可靠；这里只做命令行直跑时的兜底。
        def _open_browser():
            try:
                ok = webbrowser.open(url)
            except Exception:                       # noqa: BLE001
                ok = False
            if not ok:
                print(" 浏览器未能自动打开，请手动复制上面地址到浏览器。", flush=True)
        threading.Timer(0.8, _open_browser).start()

    config = uvicorn.Config(app, host=args.host, port=port,
                            log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        print("\n服务已停止。")
    finally:
        for p in (url_file, pid_file):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
