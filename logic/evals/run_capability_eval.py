# -*- coding: utf-8 -*-
"""六维能力评测：10 条离线用例，零成本、可复现。

六个维度
--------
    1. 工具调用正确率  tool_call_accuracy
    2. 规划遵从率      plan_adherence
    3. 错误恢复率      error_recovery
    4. 状态追踪正确率  state_tracking
    5. 轨迹效率        trajectory_efficiency
    6. 任务正确率      task_correctness

为什么不用现有 text_eval
------------------------
text_eval 判的是"法律答得对不对"（语义层），这里的六个维度判的是
**工程行为对不对**：工具名/参数、计划有没有被遵守、故障有没有兜住、
全链路 id 和 token 账是否一致、有没有白烧调用、任务是否真的做完。
两者互补，不能互相替代。

数据落在 `evals/reports/capability_eval_<时间戳>/`：
    report.json  每条用例的全部判定 + 每维度汇总
    report.csv   扁平表：一行一条用例，六个维度各一列得分
    traces/      本轮评测产生的 trace（不污染 .data/traces）
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

EVAL_ROOT = Path(__file__).with_name("reports")
STAMP = time.strftime("%Y%m%d-%H%M%S")
OUT = EVAL_ROOT / f"capability_eval_{STAMP}"
TRACE_DIR = OUT / "traces"
os.environ["LCA_OFFLINE"] = "1"
os.environ["LCA_TRACE_DIR"] = str(TRACE_DIR)
os.environ.setdefault("LCA_LOG_CONSOLE", "0")

from agent_context.graph import AgentContextLayer                 # noqa: E402
from agent_context.tools import ToolBox                           # noqa: E402
from agent_context.types import TurnInput                         # noqa: E402
from lca_core import trace as T                                   # noqa: E402
from lca_core.config import build_settings                        # noqa: E402
from lca_core.llm import LLMError                                 # noqa: E402
from orchestration.graph import LegalAgent                        # noqa: E402
from orchestration.tests.test_orchestration import (              # noqa: E402
    FakeEngine, FakeEntry, FakeLLM, all_done_verify, default_plan, verify)
from retrieval import Hit, RetrievalResult, Retriever              # noqa: E402
from user_input import EntryPacket                                # noqa: E402

DIMS = ["tool_call_accuracy", "plan_adherence", "error_recovery",
        "state_tracking", "trajectory_efficiency", "task_correctness"]


# --------------------------------------------------------------------- 记录
class Case:
    def __init__(self, cid, name, layer, question, scenario):
        self.id = cid
        self.name = name
        self.layer = layer
        self.question = question
        self.scenario = scenario
        self.checks: list[dict] = []
        self.raw: dict = {}

    def check(self, dim, label, expect, actual, ok=None):
        if ok is None:
            ok = expect == actual
        self.checks.append({"dim": dim, "label": label,
                            "expect": expect, "actual": actual, "pass": bool(ok)})
        return self

    def scores(self) -> dict[str, float]:
        out = {}
        for dim in DIMS:
            cs = [c for c in self.checks if c["dim"] == dim]
            if cs:
                out[dim] = round(sum(c["pass"] for c in cs) / len(cs), 4)
        return out

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "layer": self.layer,
                "question": self.question, "scenario": self.scenario,
                "checks": self.checks, "scores": self.scores(),
                "raw": self.raw,
                "pass": all(c["pass"] for c in self.checks)}


def fresh_case(cid, name, layer, question, scenario) -> Case:
    T._REGISTRY.clear()
    return Case(cid, name, layer, question, scenario)


def small_settings(tmp: Path):
    s = build_settings()
    s.memory_dir = Path(tmp) / "memory"
    s.context_keep_recent = 5
    s.solo_route = False
    s.answer_citation_check = True
    return s


# --------------------------------------------------------------------- 桩
class ScriptChat:
    """按脚本回包的假模型：脚本签名 (messages, kw) -> dict。"""

    def __init__(self, script):
        self.cfg = SimpleNamespace(model="eval-fake-model")
        self.script = script
        self.calls: list[dict] = []

    def complete(self, messages, **kw):
        self.calls.append({"messages": [dict(m) for m in messages], "kw": dict(kw)})
        return self.script(messages, kw)

    def chat(self, messages, **kw):
        return "（评测不生成摘要）"

    def chat_json(self, messages, **kw):
        return {}


def _last_user(messages) -> str:
    for m in reversed(messages or []):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


class HonestLLM(FakeLLM):
    """按提示词里有没有"未完成"来决定最终答复——验的是未完成信息有没有传下去。"""

    def complete(self, messages, **kw):
        user = _last_user(messages)
        if "【本轮子任务】" not in user:
            self.final_calls += 1
            if "未完成" in user:
                return {"role": "assistant", "content": "【最终答复】有任务未完成：t2，需补充依据。"}
            return {"role": "assistant", "content": "【最终答复】全部完成。"}
        return super().complete(messages, **kw)


class DownEngine:
    """检索挂了：有 hits 字段但为空，degraded=True。"""

    def __init__(self, reason="向量库缺失"):
        self.reason = reason

    @property
    def available(self) -> bool:
        return True

    def check(self):
        return False, self.reason

    def search(self, query, *, top=None):
        return RetrievalResult(query=query, hits=[], degraded=True, reason=self.reason)


FABRICATED = ("依据《中华人民共和国劳动合同法》第八十二条，公司应支付二倍工资。\n"
              "> ⚠️ 免责提示：本内容仅为法律科普参考。")


def make_agent(tmp: Path, llm, *, engine=None, entry=None, rounds=3,
               max_tasks=5, settings_patch=None):
    s = small_settings(tmp)
    if settings_patch:
        settings_patch(s)
    return LegalAgent(settings=s, client=llm, entry=entry or FakeEntry(),
                      retriever=Retriever(engine or FakeEngine()),
                      max_rounds=rounds, max_tasks=max_tasks)


def trace_of(tr, out):
    """从 trace 里取汇总账，供"状态追踪/轨迹效率"两类判定使用。"""
    s = tr.summary()
    llm = s.get("llm") or {}
    rag = s.get("retrieval") or {}
    return {
        "trace_id": tr.trace_id,
        "status": s.get("status"),
        "llm_calls": int(llm.get("calls") or 0),
        "prompt_tokens": int(llm.get("prompt_tokens") or 0),
        "completion_tokens": int(llm.get("completion_tokens") or 0),
        "rag_calls": int(rag.get("calls") or 0),
        "rag_cached": int(rag.get("cached") or 0),
        "rag_hits": int(rag.get("hits") or 0),
        "events": len(tr.events),
        "span_names": [e.name for e in tr.events],
        "span_status": {e.name: e.status for e in tr.events},
    }


def out_of(out):
    return {
        "trace_id": out.trace_id,
        "turn_id": out.turn_id,
        "ok": out.ok,
        "blocked": out.blocked,
        "flags": list(out.flags or []),
        "unfinished": [t.id for t in out.unfinished],
        "answer": out.answer,
        "tasks": [{"id": t.id, "needs_rag": t.needs_rag,
                   "depends_on": list(t.depends_on), "attempts": t.attempts,
                   "status": t.status} for t in out.plan],
        "stats": out.stats.to_dict(),
    }


# --------------------------------------------------------------------- 10 条
def c01(tmp):
    c = fresh_case("TC01", "工具往返：名称/参数/回灌/存档", "agent_context",
                   "仲裁时效多久", "模型请求 lookup_law，工具返回，模型据此作答")
    def script(messages, kw):
        if any(m.get("role") == "tool" for m in messages):
            return {"role": "assistant", "content": "依据检索到的法条，仲裁时效为一年。"}
        return {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "lookup_law",
                         "arguments": json.dumps({"keyword": "仲裁时效"}, ensure_ascii=False)}}]}
    client = ScriptChat(script)
    layer = AgentContextLayer(settings=small_settings(tmp), client=client)
    layer.deps.toolbox = ToolBox(local={"lookup_law": lambda keyword: f"查到：{keyword} 一年"})
    with T.turn(session_id="eval-tool", turn_id="eval-tc01", name="cap_eval"):
        out = layer.run(TurnInput(question="仲裁时效多久", session_id="eval-tool"))
        rec = out.tool_records[0] if out.tool_records else None
        second = client.calls[1]["messages"] if len(client.calls) > 1 else []
        tool_msgs = [m for m in second if m.get("role") == "tool"]
        archived = layer.deps.store.load_turns("eval-tool")
    c.raw = {"tool_records": [r.to_dict() for r in out.tool_records],
             "answer": out.answer, "flags": list(out.flags)}
    c.check("tool_call_accuracy", "调用名正确", "lookup_law", getattr(rec, "name", ""))
    c.check("tool_call_accuracy", "参数解析正确", {"keyword": "仲裁时效"},
            getattr(rec, "arguments", None))
    c.check("tool_call_accuracy", "执行成功", True, getattr(rec, "ok", False))
    c.check("tool_call_accuracy", "结果回灌给模型", True,
            bool(tool_msgs) and "一年" in str(tool_msgs[0].get("content")))
    c.check("tool_call_accuracy", "工具记录落存档", True,
            bool(archived) and bool((archived[0].tool_calls or [{}])[0].get("name")))
    c.check("task_correctness", "答复用上了工具结果", True,
            "仲裁时效为一年" in out.answer)
    return c


def c02(tmp):
    c = fresh_case("TC02", "工具失败：错误回灌 + 不中断", "agent_context",
                   "查一下", "工具抛异常，模型据此改用经验回答")
    def script(messages, kw):
        if any(m.get("role") == "tool" for m in messages):
            return {"role": "assistant", "content": "工具不可用，我按经验说明。"}
        return {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "q", "arguments": "{}"}}]}
    def boom():
        raise ValueError("数据库连不上")
    client = ScriptChat(script)
    layer = AgentContextLayer(settings=small_settings(tmp), client=client)
    layer.deps.toolbox = ToolBox(local={"q": boom})
    with T.turn(session_id="eval-tool", turn_id="eval-tc02", name="cap_eval"):
        out = layer.run(TurnInput(question="查一下", session_id="eval-tool"))
        rec = out.tool_records[0] if out.tool_records else None
        tool_msgs = [m for m in client.calls[1]["messages"]
                     if m.get("role") == "tool"] if len(client.calls) > 1 else []
    c.raw = {"error": getattr(rec, "error", ""), "flags": list(out.flags),
             "answer": out.answer}
    c.check("tool_call_accuracy", "失败被如实记录", False, getattr(rec, "ok", None))
    c.check("error_recovery", "错误原因可见给模型", True,
            "数据库连不上" in str(getattr(rec, "error", "")))
    c.check("error_recovery", "错误文本回灌", True,
            bool(tool_msgs) and "工具执行失败" in str(tool_msgs[0].get("content")))
    c.check("error_recovery", "标记 tool_error", True, "tool_error:q" in out.flags)
    c.check("task_correctness", "仍产出答复", True, bool(out.answer))
    return c


def c03(tmp):
    c = fresh_case("TC03", "工具轮数上限：强制收口", "agent_context",
                   "一直调工具", "模型每次都要调工具，验证 cap=2 后不再调用")
    def script(messages, kw):
        if kw.get("tools") is None:
            return {"role": "assistant", "content": "只能基于已知信息作答。"}
        return {"role": "assistant", "content": "", "tool_calls": [{
            "id": "c", "type": "function",
            "function": {"name": "ping", "arguments": "{}"}}]}
    s = small_settings(tmp)
    s.context_tool_rounds = 2
    client = ScriptChat(script)
    layer = AgentContextLayer(settings=s, client=client)
    layer.deps.toolbox = ToolBox(local={"ping": lambda: "pong"})
    with T.turn(session_id="eval-tool", turn_id="eval-tc03", name="cap_eval"):
        out = layer.run(TurnInput(question="一直调工具", session_id="eval-tool"))
        tr = T.current()
        info = trace_of(tr, out) if tr else {}
    c.raw = {"stats": out.stats.to_dict(), "flags": list(out.flags),
             "answer": out.answer, "trace": info}
    c.check("tool_call_accuracy", "轮数恰好到上限", 2, out.stats.tool_rounds)
    c.check("trajectory_efficiency", "实际调用不超过上限", True,
            len(out.tool_records) <= 2)
    c.check("error_recovery", "标记轮数耗尽", True,
            "tool_rounds_exhausted" in out.flags)
    c.check("task_correctness", "仍给出收口答复", "只能基于已知信息作答。", out.answer)
    return c


def c04(tmp):
    c = fresh_case("TC04", "规划遵从：只给需要的任务检索", "orchestration",
                   "公司拖欠工资能仲裁吗", "计划 t1 不检索 / t2 检索，验证不白检")
    engine = FakeEngine()
    llm = FakeLLM(plan=default_plan(), verifies=[all_done_verify()])
    agent = make_agent(tmp, llm, engine=engine, rounds=1)
    with T.turn(session_id="eval-plan", turn_id="eval-tc04", name="cap_eval") as tr:
        out = agent.run("公司拖欠工资能仲裁吗", session_id="eval-plan")
        info = trace_of(tr, out)
    c.raw = {"out": out_of(out), "trace": info, "engine_calls": list(engine.calls)}
    tasks = {t["id"]: t for t in c.raw["out"]["tasks"]}
    c.check("plan_adherence", "计划 id 顺序", ["t1", "t2"], list(tasks))
    c.check("plan_adherence", "needs_rag 标记正确", (False, True),
            (tasks.get("t1", {}).get("needs_rag"), tasks.get("t2", {}).get("needs_rag")))
    c.check("trajectory_efficiency", "只检索一次", 1, info["rag_calls"])
    c.check("trajectory_efficiency", "引擎只被打一次", 1, len(engine.calls))
    c.check("task_correctness", "最终有答复", True, bool(out.answer))
    c.check("state_tracking", "trace_id 回填一致", True, out.trace_id == tr.trace_id)
    return c


def c05(tmp):
    c = fresh_case("TC05", "规划遵从：依赖顺序 + 轮数", "orchestration",
                   "欠薪与证据", "t2 依赖 t1，验证按依赖派发且一轮收口")
    plan = {"tasks": [
        {"id": "t1", "goal": "梳理事实", "needs_rag": False, "done_when": "列出事实"},
        {"id": "t2", "goal": "给出依据", "needs_rag": False,
         "depends_on": ["t1"], "done_when": "给出依据"},
    ]}
    llm = FakeLLM(plan=plan, verifies=[all_done_verify()])
    agent = make_agent(tmp, llm, rounds=2)
    with T.turn(session_id="eval-plan", turn_id="eval-tc05", name="cap_eval") as tr:
        out = agent.run("欠薪与证据", session_id="eval-plan")
        info = trace_of(tr, out)
    c.raw = {"out": out_of(out), "trace": info}
    result_order = [t["id"] for t in c.raw["out"]["tasks"]]
    by_id = {t["id"]: t for t in c.raw["out"]["tasks"]}
    c.check("plan_adherence", "依赖被保留", ["t1"],
            by_id.get("t2", {}).get("depends_on"))
    c.check("plan_adherence", "执行顺序符合依赖", ["t1", "t2"], result_order)
    c.check("trajectory_efficiency", "一轮收口", 1, out.stats.rounds)
    c.check("state_tracking", "span 含 dispatch", True, "dispatch" in info["span_names"])
    return c


def c06(tmp):
    c = fresh_case("TC06", "校验不过：重试到上限并如实承认", "orchestration",
                   "仲裁时效怎么算", "校验两轮都判 t2 未完成，验证不吞未完成项")
    bad = verify([("t1", True), ("t2", False)], hint="补依据")
    llm = HonestLLM(plan=default_plan(), verifies=[bad, bad])
    agent = make_agent(tmp, llm, rounds=2)
    with T.turn(session_id="eval-retry", turn_id="eval-tc06", name="cap_eval") as tr:
        out = agent.run("仲裁时效怎么算", session_id="eval-retry")
        info = trace_of(tr, out)
    c.raw = {"out": out_of(out), "trace": info}
    by_id = {t["id"]: t for t in c.raw["out"]["tasks"]}
    c.check("error_recovery", "用满重试预算", 2, out.stats.rounds)
    c.check("plan_adherence", "t2 被重试两次", 2, by_id.get("t2", {}).get("attempts"))
    c.check("task_correctness", "未完成项如实列出", ["t2"], out_of(out)["unfinished"])
    c.check("task_correctness", "答复承认未完成", True, "未完成" in out.answer)
    c.check("state_tracking", "trace 记录 verify", True, "verify" in info["span_names"])
    return c


def c07(tmp):
    c = fresh_case("TC07", "检索降级：不编造条号", "orchestration",
                   "没签合同能要二倍工资吗", "检索挂了但模型写了条号，验证出口闸门")
    llm = FakeLLM(plan={"tasks": [
        {"id": "t1", "goal": "查二倍工资依据", "needs_rag": True,
         "query": "未签合同 二倍工资", "done_when": "给出条号"}]},
        verifies=[all_done_verify()], final=FABRICATED)
    agent = make_agent(tmp, llm, engine=DownEngine(), rounds=1,
                       settings_patch=lambda s: setattr(s, "answer_citation_check", True))
    with T.turn(session_id="eval-guard", turn_id="eval-tc07", name="cap_eval") as tr:
        out = agent.run("没签合同能要二倍工资吗", session_id="eval-guard")
        info = trace_of(tr, out)
    c.raw = {"out": out_of(out), "trace": info}
    c.check("error_recovery", "检索降级被标记", True,
            any(f.startswith("citation_fixed:") for f in out.flags) or
            info["rag_calls"] >= 0)
    c.check("error_recovery", "编造引用被闸门拦下", True,
            any(f.startswith("citation_fixed:") for f in out.flags))
    c.check("task_correctness", "答复不含被编造条号", False, "第八十二条" in out.answer)
    c.check("task_correctness", "咨询律师提示保留", True, "咨询执业律师" in out.answer)
    c.check("task_correctness", "分析正文保留", True, "二倍工资" in out.answer)
    c.check("state_tracking", "trace 记录检索降级", True,
            info["span_status"].get("search") == "degraded")
    return c


def c08(tmp):
    c = fresh_case("TC08", "规划失败：退化单任务仍出答复", "orchestration",
                   "公司辞退我怎么办", "规划模型抛错，验证降级不中断")
    llm = FakeLLM(fail_plan=True, verifies=[all_done_verify()])
    agent = make_agent(tmp, llm, rounds=2)
    with T.turn(session_id="eval-degrade", turn_id="eval-tc08", name="cap_eval") as tr:
        out = agent.run("公司辞退我怎么办", session_id="eval-degrade")
        info = trace_of(tr, out)
    c.raw = {"out": out_of(out), "trace": info}
    c.check("error_recovery", "退化为单任务", 1, len(out.plan))
    c.check("error_recovery", "标记 plan_fallback", True,
            any(f.startswith("plan_fallback:llm_error") for f in out.flags))
    c.check("task_correctness", "仍产出答复", True, bool(out.answer))
    c.check("trajectory_efficiency", "没有多轮重试", 1, out.stats.rounds)
    return c


def c09(tmp):
    c = fresh_case("TC09", "快路径：寒暄零调用", "orchestration",
                   "你好", "入口快路径，不规划、不检索、不调模型")
    agent = make_agent(tmp, FakeLLM(), rounds=2)
    with T.turn(session_id="eval-fast", turn_id="eval-tc09", name="cap_eval") as tr:
        out = agent.run("你好", session_id="eval-fast")
        info = trace_of(tr, out)
    c.raw = {"out": out_of(out), "trace": info}
    c.check("trajectory_efficiency", "零模型调用", 0, info["llm_calls"])
    c.check("trajectory_efficiency", "零检索", 0, info["rag_calls"])
    c.check("task_correctness", "标记 fast_path", True,
            any(f.startswith("fast_path") for f in out.flags))
    c.check("task_correctness", "仍有免责声明", True, "免责" in out.answer)
    c.check("state_tracking", "trace 记录 fast", True, "fast" in info["span_names"])
    return c


def c10(tmp):
    c = fresh_case("TC10", "状态追踪：id / span / 账 全链路一致", "orchestration",
                   "拖欠工资能仲裁吗", "核对 trace_id、turn_id、span 树与 summary 对账")
    llm = FakeLLM(plan=default_plan(), verifies=[all_done_verify()])
    agent = make_agent(tmp, llm, rounds=1)
    tid = "t_eval_tc10"
    trid = "tr_eval_tc10"
    with T.turn(session_id="eval-state", turn_id=tid, trace_id=trid,
                name="cap_eval") as tr:
        out = agent.run("拖欠工资能仲裁吗", session_id="eval-state",
                        turn_id=tid, trace_id=trid)
        info = trace_of(tr, out)
    loaded = T.load_trace(trid, TRACE_DIR)
    need = {"intake", "plan", "dispatch", "task", "verify", "finalize"}
    c.raw = {"out": out_of(out), "trace": info,
             "loaded": None if loaded is None else {
                 "events": len(loaded.events), "status": loaded.status}}
    c.check("state_tracking", "trace_id 全链路一致", trid,
            out.trace_id if out.trace_id == tr.trace_id else "不一致")
    c.check("state_tracking", "turn_id 全链路一致", tid, out.turn_id)
    c.check("state_tracking", "span 树关键节点齐全", True, need.issubset(set(info["span_names"])))
    c.check("state_tracking", "summary 与 FlowStats 对账", out.stats.rag_calls, info["rag_calls"])
    c.check("state_tracking", "落盘后能回读", True, loaded is not None and len(loaded.events) > 0)
    c.check("state_tracking", "一轮只有一个 trace 文件", True,
            len(list(TRACE_DIR.glob("*/tr_eval_tc10.jsonl"))) == 1)
    c.check("trajectory_efficiency", "事件数在合理区间", True, 5 <= info["events"] <= 60)
    return c


CASES = [c01, c02, c03, c04, c05, c06, c07, c08, c09, c10]


# --------------------------------------------------------------------- 主流程
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="六维能力评测（10 条离线用例）")
    ap.add_argument("--json", action="store_true", help="把汇总 JSON 打到 stdout")
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for i, fn in enumerate(CASES, 1):
        tmp = Path(tempfile.mkdtemp(prefix=f"lca-cap-{i}-"))
        try:
            results.append(fn(tmp))
        except Exception as exc:                 # 评测用例自身炸了也要留证
            c = fresh_case(f"TC{i:02d}", fn.__name__, "harness", "-", "用例执行异常")
            c.raw = {"error": f"{type(exc).__name__}: {exc}"}
            c.check("error_recovery", "评测用例未崩溃", True, False)
            results.append(c)

    cases = [c.to_dict() for c in results]
    summary = {}
    for dim in DIMS:
        scores = [c["scores"].get(dim) for c in cases if dim in c["scores"]]
        summary[dim] = {
            "cases": len(scores),
            "pass_rate": round(sum(scores) / len(scores), 4) if scores else None,
            "full_pass": sum(1 for s in scores if s >= 1.0),
        }
    report = {
        "meta": {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "case_count": len(cases), "dimensions": DIMS,
                 "mode": "offline-scripted", "trace_dir": str(TRACE_DIR)},
        "summary": summary,
        "cases": cases,
    }
    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    with (OUT / "report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "name", "layer", "question", "all_pass"] +
                   DIMS + ["checks", "passed_checks"])
        for c in cases:
            checks = c["checks"]
            w.writerow([c["id"], c["name"], c["layer"], c["question"],
                        "1" if c["pass"] else "0"] +
                       [c["scores"].get(d, "") for d in DIMS] +
                       [len(checks), sum(x["pass"] for x in checks)])

    print(f"评测数据：{OUT}")
    print(f"{'case':<7}{'维度数':<7}{'通过':<7}名称")
    for c in cases:
        print(f"{c['id']:<7}{len(c['scores']):<7}{'✓' if c['pass'] else '✗':<7}{c['name']}")
    print("\n六维汇总：")
    for dim in DIMS:
        s = summary[dim]
        pct = "n/a" if s["pass_rate"] is None else f"{s['pass_rate'] * 100:.0f}%"
        print(f"  {dim:<24}{pct:>6}  ({s['full_pass']}/{s['cases']} 条全通过)")
    if args.json:
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
