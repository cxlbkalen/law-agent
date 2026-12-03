# -*- coding: utf-8 -*-
"""纯文本评测：拿真模型跑一遍完整链路，把"花了多少、错了哪里"记下来。

与 `run_debate_eval.py` 的分工
------------------------------
那个只测辩论的**规则层**（纯函数、零成本）；这个测**整条链**：输入层 → 规划 →
逐任务执行（真检索）→ 校验 →（辩论）→ 汇总。要花钱，所以条数很少、每题只跑一次。

为什么不用 LegalAgent 门面
--------------------------
出口终检要拿"本轮真实命中"才能判断答案里有没有编造条号，而 `FlowOutput` 有意
不带 hits（那是内部细节）。所以这里直接 `build_graph` + `invoke`，从 state 里
取 `rag_results`，自己 merge 一遍——评测可以看内部，产品接口不必为评测让步。

每条自动判定（只判机械可判的）
------------------------------
    fast          计划为空 + fast_path 标记（说明零调用就收口了）
    no_debate     没有 DebateResult（白名单外的问题不该辩）
    debate        拿到 DebateResult 且正方有论点
    degraded_ok   检索不可用时，答案里承认没依据、不出现非法条号

语义质量（答得好不好）不在这里判——那需要人工或更强的评审模型，
机器打分只会给出虚假的确定感。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

GOLDEN = Path(__file__).with_name("text_golden.jsonl")
REPORT_DIR = Path(__file__).with_name("reports")

# 出口终检把查不到出处的条号替换成这句。答案里还剩几处，就说明护栏自己漏了几处。
_UNVERIFIED_MARK = "无法核实"


def load_rows(path: Path | None = None) -> list[dict]:
    rows = []
    with io.open(path or GOLDEN, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _citations(text: str) -> int:
    """答案里出现了几处「《法规》第N条」。"""
    import re
    return len(re.findall(r"《[^》]{2,40}》\s*第[0-9一二三四五六七八九十百千零〇两]{1,8}条", text or ""))


def _fabricated_from_flags(flags) -> int:
    """从出口终检留下的 `citation_fixed:N` 汇总编造处数。

    这是唯一可信来源。答案交到评测手里时已被改写，回算永远得到 0。
    """
    n = 0
    for f in flags or []:
        if isinstance(f, str) and f.startswith("citation_fixed:"):
            try:
                n += int(f.split(":", 1)[1] or 0)
            except ValueError:      # 标记格式坏了不该让整轮评测崩
                continue
    return n


def run_one(row: dict, *, rounds: int = 1, no_debate: bool = False) -> dict:
    from lca_core import trace as T
    from lca_core.config import build_settings
    from orchestration.graph import build_graph
    from orchestration.nodes import build_deps, reset_state

    s = build_settings()
    if no_debate:
        s.debate_enabled = False
    deps = build_deps(settings=s, max_rounds=rounds)
    graph = build_graph(deps)
    state = reset_state(row["question"], session_id=f"eval-{row['id']}",
                        token_budget=int(s.token_budget or 0),
                        rag_calls_base=int(getattr(deps.retriever, "calls", 0) or 0))
    t0 = time.perf_counter()
    # 包一层 turn()：否则 trace 不落盘、token 也只统计到任务调用，
    # 规划和校验的消耗会凭空消失——评测数据必须包含全部调用。
    with T.turn(session_id=f"eval-{row['id']}", turn_id=f"eval-{row['id']}",
                name="text_eval") as tr:
        final = graph.invoke(state)
        summary = tr.summary()
        # 分环节耗时：光有总时长说明不了"优化生效在哪"。
        # 这里按编排层的节点名聚合，`task` 是全部子任务之和（不是墙钟）——
        # 并发之后二者不再相等，看的是"花了多少任务时间"。
        stage_ms: dict[str, float] = {}
        verify_mode = ""
        for e in tr.events:
            if e.stage != "orchestration":
                continue
            stage_ms[e.name] = round(stage_ms.get(e.name, 0.0) + (e.ms or 0.0), 1)
            if e.name == "verify":
                verify_mode = str((e.attrs or {}).get("mode") or "")
    elapsed = int((time.perf_counter() - t0) * 1000)
    tok = summary.get("llm") or {}
    total_tokens = int(tok.get("prompt_tokens", 0)) + int(tok.get("completion_tokens", 0))
    llm_calls = int(tok.get("calls", 0))
    out = final.get("output")
    if out is None:
        return {"id": row["id"], "ok": False, "error": "图没有产出", "elapsed_ms": elapsed}

    merged = deps.retriever.merge(final.get("rag_results") or [], max_hits=12)
    answer = out.answer or ""
    flags = list(out.flags or [])
    debate = out.debate

    # 「编造了几处」只能从出口终检留下的 citation_fixed:N 读。
    # 不能用 sanitize_answer_citations 回算：交到手里的答案已经被它改写过一遍，
    # 再跑一次必然是 0——那样这个指标永远显示"没有幻觉"，比不报更糟。
    fabricated = _fabricated_from_flags(flags)
    # 护栏自身的失败模式：替换文案不该作为"引用"残留在正文里被当成本次依据
    residual = answer.count(_UNVERIFIED_MARK)

    verdict = {
        "id": row["id"], "question": row["question"], "expect": row.get("expect", ""),
        "elapsed_ms": elapsed,
        "tokens": total_tokens,                    # 全链路（含规划/校验/汇总）
        "task_tokens": int(out.stats.tokens_used or 0),   # 仅任务执行
        "llm_calls": llm_calls,
        "rounds": int(out.stats.rounds or 0),
        "tasks": len(out.plan or []),
        "rag_calls": int(out.stats.rag_calls or 0),
        "rag_hits": len(merged),
        # 当轮命中本身要存下来。否则事后想复核"这条到底有没有出处"，
        # 只能去翻 memory 存档——而存档是多轮累积的，条数口径和评测时未必一致。
        "hits": [{"title": getattr(h, "title", "") or "",
                  "article": getattr(h, "article", "") or ""} for h in merged],
        "debate": (None if debate is None else
                   {"ok": debate.ok, "reason": debate.degrade_reason,
                    "confidence": debate.confidence,
                    "points": len(debate.adjudication.disputed_points) if debate.adjudication else 0,
                    "attacks": debate.rebuttal.count() if debate.rebuttal else 0}),
        "citations_in_answer": _citations(answer),          # 改写后仍在正文里的（可核的）
        "citations_attempted": _citations(answer) + fabricated,   # 模型本来写了多少处
        "fabricated_citations": fabricated,                  # 出口终检拦下的编造条号数
        "unverified_residual": residual,                     # 替换文案残留（应为 0）
        "disclaimer": ("免责" in answer or "仅供参考" in answer),
        "answer_chars": len(answer),
        "stage_ms": stage_ms,                                # 分环节耗时（编排节点名 → ms）
        "verify_mode": verify_mode,                          # auto / rules / model
        "reasoning_tokens": int((summary.get("llm") or {}).get("reasoning_tokens") or 0),
        "flags": flags,
        "unfinished": [t.id for t in out.unfinished],
        "answer_head": answer[:600],
        "answer_all": answer,
    }
    verdict["pass"] = _judge(verdict)
    return verdict


def _judge(v: dict) -> bool:
    """只判机械可判的项，语义质量留给人看。"""
    expect = v.get("expect")
    if expect == "fast":
        return v["tasks"] == 0 and any(f.startswith("fast_path") for f in v["flags"])
    if expect == "no_debate":
        return v["debate"] is None
    if expect == "debate":
        return v["debate"] is not None and v["debate"]["ok"]
    if expect == "degraded_ok":
        # 检索没命中时必须承认，且模型自己一个没处可查的条号都不许写
        return v["fabricated_citations"] == 0 and (
            "建议咨询律师" in v.get("answer_all", "") or "未检索到" in v.get("answer_all", ""))
    return True


def recheck(paths=None) -> int:
    """不调模型，用已存盘的成绩按当前口径重算一遍。

    用途是修口径：`fabricated_citations` 曾经恒为 0，历史报告里的那个字段不可信，
    但 `flags` 里的 `citation_fixed:N` 是当时真写下来的。重算 = 从 flags 复原，
    不重新问模型，所以既不改动事实，也不花钱。
    """
    files = [Path(p) for p in (paths or [])]
    if not files:
        files = sorted(REPORT_DIR.glob("text_eval_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        print("没有找到评测报告。")
        return 2

    latest: dict[str, dict] = {}
    for f in files:
        with io.open(f, encoding="utf-8") as fh:
            for r in json.load(fh).get("results", []):
                latest[r["id"]] = r          # 后写覆盖先写 = 取最新一次

    rows = []
    for tid in sorted(latest):
        r = dict(latest[tid])
        flags = list(r.get("flags") or [])
        ans = r.get("answer_all") or ""
        fab = _fabricated_from_flags(flags)
        r["fabricated_citations"] = fab
        r["citations_in_answer"] = _citations(ans)
        r["citations_attempted"] = r["citations_in_answer"] + fab
        r["unverified_residual"] = ans.count(_UNVERIFIED_MARK)
        r["pass"] = _judge(r) if r.get("error") is None else False
        rows.append(r)

    print(f"{'id':8}{'判定':6}{'耗时':>9}{'token':>9}{'调用':>6}{'引用':>6}{'被拦':>6}  辩论")
    for r in rows:
        mark = "PASS" if r["pass"] else "FAIL"
        db = r.get("debate") or {}
        dbs = (db.get("status") or ("ok" if db.get("ok") else db.get("reason") or "-")) \
            if isinstance(db, dict) else "-"
        print(f"{r['id']:8}{mark:6}{r.get('elapsed_ms', 0) / 1000:8.1f}s"
              f"{int(r.get('tokens') or 0):9}{int(r.get('llm_calls') or 0):6}"
              f"{r['citations_in_answer']:6}{r['fabricated_citations']:6}  {dbs}")
    n = len(rows)
    ok = sum(1 for r in rows if r["pass"])
    tot_s = sum(r.get("elapsed_ms", 0) for r in rows) / 1000
    tot_k = sum(int(r.get("tokens") or 0) for r in rows)
    print(f"\n{ok}/{n} 通过｜{tot_k} token｜{tot_s:.0f} s"
          f"（平均 {tot_s / n:.0f} s / {tot_k / n:.0f} token）")
    return 0 if ok == n else 1


def audit_citations(paths=None) -> int:
    """用**当前**护栏重扫历史答复，看当时记的"可核引用"是不是虚高。

    数据来源是每轮的 `rag_text` 存档（真实召回）+ 报告里存下的答复全文。
    不调模型，零成本。历史报告里的数字是当时那版护栏算的，护栏一改，
    旧数字就不再是事实——这个命令就是把它们按新口径重算一遍。

    注意：存档被留存策略清掉后无法审计，所以要在报告仍新鲜时跑。
    """
    import re
    from orchestration.debate.citations import sanitize_answer_citations
    from retrieval import Hit

    files = [Path(p) for p in (paths or [])]
    if not files:
        files = sorted(REPORT_DIR.glob("text_eval_*.json"), key=lambda p: p.stat().st_mtime)
    total_cited = total_old = total_new = 0
    print(f"{'id':9}{'当时被拦':>8}{'当前应拦':>9}{'答案引用':>9}  说明")
    for f in files:
        data = json.load(io.open(f, encoding="utf-8"))
        for r in data.get("results", []):
            ans = r.get("answer_all") or ""
            if not ans:
                continue
            saved = r.get("hits")
            if saved is not None:
                hits = [Hit(title=h.get("title", ""), article=h.get("article", ""),
                            text="", category="", validity="有效", score=1.0)
                        for h in saved]
                source = "报告内命中"
            else:
                # 老报告没存命中，只能从 memory 存档猜。存档是多轮累积的，
                # 条数口径可能与评测当时不一致——这种结果只当参考，不当结论。
                memory = REPO / ".data" / "memory" / f"eval-{r['id']}" / "turns.jsonl"
                if not memory.exists():
                    continue
                turns = [json.loads(l) for l in io.open(memory, encoding="utf-8") if l.strip()]
                if not turns:
                    continue
                hits = []
                for line in (turns[-1].get("rag_text") or "").splitlines():
                    m = re.match(r"【法条\d+】(《.+?》.*?)｜", line)
                    if m:
                        full = m.group(1)
                        hits.append(Hit(title=full, article=full, text="", category="",
                                        validity="有效", score=1.0))
                source = "memory 推断"
            from orchestration.debate.citations import _CITE
            cited = len(_CITE.findall(ans))
            _, newly = sanitize_answer_citations(ans, hits)
            old = int(r.get("fabricated_citations") or 0)
            # 存档推断只有在条数与报告记录的 rag_hits 一致时才采信：
            # 多轮累积的存档很容易跟当轮评测口径对不上，那种只能看不能算。
            reliable = (source == "报告内命中" or
                        len(hits) == int(r.get("rag_hits") or -1))
            flag = ("  ← 旧护栏漏掉" if newly > old else "")
            if not reliable:
                flag += "（命中条数与报告不符，仅参考）"
            print(f"{r['id']:9}{old:8}{newly:9}{cited:9}{flag}")
            if reliable:
                total_cited += cited
                total_old += old
                total_new += newly
    print(f"\n合计（只计口径可信的轮次）：答案引用 {total_cited} 处｜当时拦下 {total_old}"
          f"｜按当前口径应拦 {total_new}")
    if total_cited:
        print(f"真实可核率 {(total_cited - total_new) / total_cited:.0%}"
              "（分母是答复里仍存在的引用，不含当时已被替换掉的）")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="纯文本端到端评测（真调模型，花钱）")
    ap.add_argument("--only", default="", help="只跑指定 id，逗号分隔")
    ap.add_argument("--limit", type=int, default=0, help="最多跑几条")
    ap.add_argument("--rounds", type=int, default=1, help="重试轮数上限（评测固定 1 轮更省）")
    ap.add_argument("--no-debate", action="store_true", help="关掉辩论（省 3 次调用）")
    ap.add_argument("--out", default="", help="报告路径（默认 evals/reports/）")
    ap.add_argument("--golden", default="", help="题集文件（默认 evals/text_golden.jsonl）")
    ap.add_argument("--recheck", nargs="*", default=None, metavar="JSON",
                    help="不调模型，按当前口径重算历史报告（零成本）")
    ap.add_argument("--audit", nargs="*", default=None, metavar="JSON",
                    help="用当前引用护栏 + 历史召回存档，重扫历史答复（零成本）")
    args = ap.parse_args(argv)

    if args.recheck is not None:
        return recheck(args.recheck)
    if args.audit is not None:
        return audit_citations(args.audit)

    if os.environ.get("LCA_OFFLINE", "").strip().lower() in ("1", "true", "on"):
        print("当前是离线模式：真模型调用会被拒绝。用 LCA_OFFLINE=0 再跑。")
        return 2

    rows = load_rows(Path(args.golden) if args.golden else None)
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        rows = [r for r in rows if r["id"] in want]
    if args.limit > 0:
        rows = rows[:args.limit]

    print(f"共 {len(rows)} 条｜往返轮数上限 {args.rounds}｜辩论 "
          f"{'关' if args.no_debate else '按配置'}")
    results = []
    total_t0 = time.perf_counter()
    for i, row in enumerate(rows, 1):
        print(f"\n[{i}/{len(rows)}] {row['id']}｜{row['question']}")
        try:
            v = run_one(row, rounds=args.rounds, no_debate=args.no_debate)
        except Exception as exc:                       # noqa: BLE001
            v = {"id": row["id"], "question": row["question"],
                 "expect": row.get("expect", ""), "pass": False,
                 "error": f"{type(exc).__name__}: {exc}"}
        results.append(v)
        mark = "PASS" if v.get("pass") else "FAIL"
        print(f"  {mark}｜{v.get('elapsed_ms', 0)} ms｜{v.get('tokens', 0)} tok"
              f"｜调用 {v.get('llm_calls', 0)} 次｜任务 {v.get('tasks', 0)}"
              f"｜检索 {v.get('rag_calls', 0)}/{v.get('rag_hits', 0)}"
              f"｜引用 可核{v.get('citations_in_answer', 0)}/被拦{v.get('fabricated_citations', 0)}"
              f"｜辩论 {v.get('debate')}")
        if v.get("flags"):
            print(f"  标记：{','.join(v['flags'])}")
        st = v.get("stage_ms") or {}
        if st:
            hot = sorted(st.items(), key=lambda kv: -kv[1])[:4]
            print("  环节：" + "｜".join(f"{k} {ms / 1000:.1f}s" for k, ms in hot)
                  + (f"｜verify={v.get('verify_mode')}" if v.get("verify_mode") else ""))

    passed = sum(1 for v in results if v.get("pass"))
    tokens = sum(int(v.get("tokens") or 0) for v in results)
    elapsed = int(time.perf_counter() - total_t0)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = Path(args.out) if args.out else REPORT_DIR / f"text_eval_{stamp}.json"
    from lca_core.redact import redact_obj
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump({"passed": passed, "total": len(results), "tokens": tokens,
                   "elapsed_ms": elapsed * 1000, "results": redact_obj(results)},
                  f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"{passed}/{len(results)} 通过｜{tokens} token｜总耗时 {elapsed} s｜报告 {path}")
    for v in results:
        if not v.get("pass"):
            print(f"  ✗ {v['id']}（{v.get('expect')}）{v.get('error', '')}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
