# -*- coding: utf-8 -*-
"""规划与校验：两次"结构化的模型调用"，都要求返回 JSON。

为什么要容错到这种程度：这类 JSON 有三个常见坏法——
    · 包一层 {"tasks": [...]} 还是直接给 [...]，模型自己都摇摆；
    · id 重复 / 引用了不存在的依赖 / goal 为空；
    · 一次给 9 个任务，把一个简单问题拆成论文。
任何一条没处理，下游的 dispatch 就会死循环或空转。所以入口处一律"清洗到能跑"，
宁可退化成单任务，也不让图卡住。
"""
from __future__ import annotations

import json

from lca_core.llm import LLMError

from .consult_mode import MODE_CASE
from .prompts import Prompts
from .types import (DEBATE_TASK_TYPES, STATUS_SKIPPED, TASK_TYPE_GENERAL, Task,
                    TaskResult, VerifyReport)

MAX_TASK_TOKENS = 1800      # 思考模型的推理也占预算；规划不需要长篇输出
VERIFY_TOKENS = 1200        # 只判断 done / missing，问一句"做完没有"不该花 2000

# 答案里的「我还没做完」自认。这类措辞是"没做完"最硬的证据：
# 不是外部评委猜的，是产出者自己写的。
# 刻意不收「待确认」——那是留给用户补充的事实项（"待确认是否已离职"），
# 属于正常写法，把它算成未完成会让好答案被无谓重试。
_INCOMPLETE_MARKERS = ("尚未核对", "未核对", "尚未查", "未查清", "还没核",
                       "未能确认", "无法确认")


class Planner:
    def __init__(self, client=None, *, prompts: Prompts | None = None,
                 max_tasks: int = 5, max_rounds: int = 3):
        self.client = client
        self.prompts = prompts or Prompts()
        self.max_tasks = max(1, int(max_tasks))
        self.max_rounds = max(1, int(max_rounds))

    # ------------------------------------------------------------------ 规划
    def plan(self, question: str, *, case_hint: str = "",
             mode: str = "knowledge") -> tuple[list[Task], list[str]]:
        """返回 (任务列表, 标记)。模型不可用或解析失败时退化为单任务，保证流程能走完。

        mode 决定规划口径：科普提问不该出现"向用户索要案情"的任务，
        案件咨询则要有一个把事实问全的任务。提示词之外还有一道代码兜底
        （见下方 drop clarify），因为模型未必听话。
        """
        if self.client is None:
            return [_fallback_task(question)], ["plan_fallback:no_client"]

        user = f"【用户问题】\n{question}\n"
        if case_hint:
            user += f"\n【已知案情要素】\n{case_hint}\n"
        try:
            data = self.client.chat_json(
                [{"role": "system", "content": self.prompts.plan_for(mode)},
                 {"role": "user", "content": user}],
                temperature=0.0, max_tokens=MAX_TASK_TOKENS)
        except LLMError as exc:
            return [_fallback_task(question)], [f"plan_fallback:llm_error:{exc}"]

        tasks = self._coerce_tasks(data)
        if not tasks:
            return [_fallback_task(question)], ["plan_fallback:unparsable"]
        flags = []
        if mode != MODE_CASE:
            kept = [t for t in tasks if t.kind != "clarify"]
            if len(kept) != len(tasks):
                flags.append(f"drop_clarify:{len(tasks) - len(kept)}")
                tasks = kept or [_fallback_task(question)]
        if len(_raw_items(data)) > self.max_tasks:
            flags.append(f"plan_trimmed:{len(_raw_items(data))}->{self.max_tasks}")
        return tasks, flags

    def _coerce_tasks(self, data) -> list[Task]:
        items = _raw_items(data)[: self.max_tasks]
        out: list[Task] = []
        seen: set[str] = set()
        for i, raw in enumerate(items, 1):
            if not isinstance(raw, dict):
                continue
            goal = str(raw.get("goal") or "").strip()
            if not goal:
                continue
            tid = str(raw.get("id") or f"t{i}").strip() or f"t{i}"
            while tid in seen:                       # id 撞了就顺延，不能覆盖前面的任务
                tid = f"{tid}_{i}"
            needs_rag = bool(raw.get("needs_rag"))
            query = str(raw.get("query") or "").strip()
            if needs_rag and not query:
                query = goal[:80]                    # 没给检索词就用目标当前缀，别空着
            # 只保留指向已接受任务的依赖，防止指向未来任务造成死等
            deps = [d for d in (raw.get("depends_on") or [])
                    if isinstance(d, str) and d in seen]
            out.append(Task(
                id=tid, goal=goal, needs_rag=needs_rag, query=query,
                done_when=str(raw.get("done_when") or "").strip(),
                depends_on=deps, kind=str(raw.get("kind") or "analysis"),
                task_type=_task_type(raw.get("task_type"))))
            seen.add(tid)
        return out

    # ------------------------------------------------------------------ 校验
    def verify(self, question: str, tasks: list[Task],
               results: list[TaskResult]) -> VerifyReport:
        if self.client is None:
            return VerifyReport(all_done=True, degraded=True,
                                hint="", items=[{"id": t.id, "done": True,
                                                 "reason": "未接入模型，跳过校验"}
                                                for t in tasks])
        by_id = {r.task_id: r for r in results}
        lines = [f"【用户问题】\n{question}\n", "【任务与实际产出】"]
        for t in tasks:
            if t.status == STATUS_SKIPPED:
                continue
            r = by_id.get(t.id)
            lines.append(
                f"\n### {t.id}\n目标：{t.goal}\n完成标准：{t.done_when or '（未写）'}"
                f"\n需要检索：{'是' if t.needs_rag else '否'}"
                f"\n检索情况：{_rag_note(r)}"
                f"\n产出：{r.digest() if r else '（未执行）'}")
        try:
            data = self.client.chat_json(
                [{"role": "system", "content": self.prompts.verify},
                 {"role": "user", "content": "\n".join(lines)}],
                temperature=0.0, max_tokens=VERIFY_TOKENS)
        except LLMError:
            # 校验器坏了就按"接受"处理：不能再让整轮对话卡在校验上
            return VerifyReport(all_done=True, degraded=True,
                                items=[{"id": t.id, "done": True,
                                        "reason": "校验器不可用，按已接受处理"}
                                       for t in tasks])

        return self._coerce_verify(data, tasks, results)

    def verify_rules(self, tasks: list[Task],
                     results: list[TaskResult]) -> VerifyReport:
        """零模型校验：用可观察的事实判断完成度。

        比模型校验粗——它看不出"答了一堆但答非所问"，但能挡住最常见的几种假完成：
        没产出、产出为空、要法条却一条没检到、**答案自己承认没做完**。
        用在延迟预算紧张或模型已经很贵的场景（`LCA_VERIFY_MODE=rules`）。

        规则判定保守：拿不准时判**未完成**，让下一轮重试；绝不因为"看起来差不多"
        就把空话放过。注意"保守"带来的漏判比误判危险得多——误判只会多一次模型复核
        （`auto` 模式就这么用），漏判会让没做完的答案被当成完成交出去。
        """
        by_id = {r.task_id: r for r in results}
        items: list[dict] = []
        notes: list[str] = []
        for t in tasks:
            if t.status == STATUS_SKIPPED:
                items.append({"id": t.id, "done": True, "reason": "按计划跳过"})
                continue
            r = by_id.get(t.id)
            reason = ""
            if r is None:
                reason = "没有执行结果"
            elif not r.ok:
                reason = r.error or "任务执行失败"
            elif len((r.answer or "").strip()) < 20:
                reason = "产出过短，不足以支撑结论"
            elif t.needs_rag and not r.rag_skipped and not r.rag_hits:
                reason = "需要法条依据但没有命中（检索降级或未检到）"
            else:
                # 模型自己在答案里写了"尚未核对/未能确认"——这句话本身就是"没做完"的
                # 最硬证据，比任何启发式都可靠。只认明确的自我承认，不认"待确认"
                # （那是留给用户补充的事实项，不是分析没做完）。
                hit = next((m for m in _INCOMPLETE_MARKERS if m in (r.answer or "")), "")
                if hit:
                    reason = f"答案自称未完成（出现「{hit}」）"
            if reason:
                items.append({"id": t.id, "done": False, "reason": reason})
                notes.append(f"{t.id}：{reason}")
            else:
                items.append({"id": t.id, "done": True, "reason": "产出具体且依据齐全"})
        missing = [i["id"] for i in items if not i["done"]]
        return VerifyReport(items=items, all_done=not missing, missing=missing,
                            hint="；".join(notes), degraded=False)

    def _coerce_verify(self, data, tasks: list[Task],
                       results: list[TaskResult]) -> VerifyReport:
        items: list[dict] = []
        raw_items = data.get("items") if isinstance(data, dict) else data
        by_id = {}
        if isinstance(raw_items, list):
            for raw in raw_items:
                if not isinstance(raw, dict):
                    continue
                tid = str(raw.get("id") or "").strip()
                if tid:
                    by_id[tid] = raw
        ran = {r.task_id for r in results if r.ok}
        for t in tasks:
            if t.status == STATUS_SKIPPED:
                continue          # 已决定不做的，不再计入完成度（否则永远差一项）
            raw = by_id.get(t.id) or {}
            if raw:
                done = bool(raw.get("done"))
                reason = str(raw.get("reason") or "")
            else:
                # 校验器漏了这条：按"有没有产出"兜底，而不是默认判否
                done = t.id in ran
                reason = "" if done else "校验结果未覆盖该任务，且没有产出"
            # 没有产出却说完成了 —— 以产出为准。这是防"模型自我感觉良好"的最后一道闸
            if done and t.id not in ran:
                done = False
                reason = reason or "没有实际产出，不算完成"
            items.append({"id": t.id, "done": done, "reason": reason})

        missing = [i["id"] for i in items if not i["done"]]
        hint = str((data or {}).get("hint") or "") if isinstance(data, dict) else ""
        declared = bool(data.get("all_done")) if isinstance(data, dict) else False
        # all_done 与 items 冲突时以 items 为准：逐条的判断更可信
        all_done = (not missing) if items else declared
        return VerifyReport(all_done=all_done, items=items, missing=missing, hint=hint)


# --------------------------------------------------------------------- 工具
def _raw_items(data) -> list:
    if isinstance(data, dict):
        for key in ("tasks", "plan", "items", "subtasks"):
            v = data.get(key)
            if isinstance(v, list):
                return v
        return []
    if isinstance(data, list):
        return data
    return []


def _task_type(value) -> str:
    """任务类型只认白名单里的三种，其余一律 general。

    这是"要不要开辩论"的唯一开关来源，宁可退化成 general（不辩），
    也不能因为模型写了个自造类型就让三个 Agent 白跑一趟。
    """
    v = str(value or "").strip()
    return v if v in DEBATE_TASK_TYPES else TASK_TYPE_GENERAL


def _rag_note(r: TaskResult | None) -> str:
    if r is None:
        return "—"
    if r.rag_skipped:
        return "未检索（任务不需要）"
    if r.rag_degraded:
        return "检索不可用（无依据，需谨慎）"
    return f"命中 {r.rag_hits} 条"


def _fallback_task(question: str) -> Task:
    """退化计划：一个问题一个任务。保证"规划失败"不等于"这轮没回答"。"""
    q = (question or "").strip()
    return Task(
        id="t1",
        goal="综合回答用户提出的法律问题",
        needs_rag=True,
        query=q[:80],
        done_when="给出明确结论，并引用至少一条对应的法律依据",
        kind="analysis")


def dump_plan(tasks: list[Task]) -> str:
    return "\n".join(f"  {t.one_line()}" for t in tasks) or "  （空计划）"


def plan_to_json(tasks: list[Task]) -> str:
    return json.dumps([t.to_dict() for t in tasks], ensure_ascii=False, indent=2)
