# -*- coding: utf-8 -*-
"""`.data/` 的保留策略：按天轮转、按量兜底，删之前先出清单。

问题在哪
--------
`.data/traces` 一天一个目录、一轮一个文件；`.data/memory` 一个会话一个目录、
一轮一行。都是"只增不减"的追加写。开发机上跑两周就能攒出一个 G，
更麻烦的是：**法律咨询的会话原文长期躺在盘上**，脱敏只是遮了号码，
"张三欠我钱、怎么打"这类事实还在。留存时间本身就是风险面。

所以这里做三件事，按破坏性从小到大排列：

    ① 按天轮转   超过保留期的日目录 / 冷会话 / 旧去重历史，整块删除
                  （默认 trace 14 天、memory 90 天、sessions 14 天）
    ② 按量兜底   总量超过 `max_mb` 时，从最旧的开始删到线下（防止一口气灌爆磁盘）
    ③ 索引同步   删文件必须同时裁 `index.jsonl`，否则 list/stats 会留一堆幽灵记录

三条安全约束
------------
1. **默认只出清单，不动文件**。`python -m lca_core prune` 打印要删什么、为什么、
   占多大；确认后加 `--apply` 才真删。这是"清理个人数据"该有的姿态。
2. **只在自己写过的目录里动手**。根目录的候选必须长得像日期（`YYYY-MM-DD`）
   或是 memory 下的会话目录；认不出来的东西一律跳过并报出来。
3. **删失败不中断**。单个文件被占用就跳过，继续处理下一个，最后统一报数。

不动的东西
----------
· 当前这一天的 trace 不删，哪怕保留期填 0（正在写的文件删了没意义）；
· 会话目录按 `meta.json` 的 `updated_at` 判活，正在用的会话不会被删；
· `turns.jsonl` 内部不截断：只整块删会话，不做"保留最近 N 轮"的裁剪——
  裁掉中间几轮会让摘要的 `through_index` 对不上，宁可整块删。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

__all__ = ["Item", "Plan", "plan", "plan_traces", "plan_memory", "plan_sessions",
           "apply", "DATA_DIR", "DEFAULT_TRACE_DAYS", "DEFAULT_MEMORY_DAYS",
           "DEFAULT_SESSION_DAYS"]

DATA_DIR = Path(__file__).resolve().parents[1] / ".data"
DEFAULT_TRACE_DAYS = 14
DEFAULT_MEMORY_DAYS = 90
DEFAULT_SESSION_DAYS = 14

_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class Item:
    """一条待删记录。`reason` 要能直接念给用户听。"""

    path: Path
    kind: str            # trace_day / trace_file / memory_session
    reason: str
    size: int = 0
    files: int = 1

    def line(self) -> str:
        size = _human(self.size)
        return f"  {self.kind:<15}{size:>9}  {self.path}  （{self.reason}）"


@dataclass
class Plan:
    items: list[Item] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)   # 认不出来/不能删的，如实报
    kept: int = 0                                      # 保留了多少个单元

    @property
    def size(self) -> int:
        return sum(i.size for i in self.items)

    @property
    def files(self) -> int:
        return sum(i.files for i in self.items)

    def brief(self) -> str:
        if not self.items:
            return f"没有需要清理的内容（保留 {self.kept} 项）"
        return (f"待清理 {len(self.items)} 项 / {self.files} 个文件 / "
                f"{_human(self.size)}（保留 {self.kept} 项）")

    def render(self) -> str:
        out = [self.brief()]
        out += [i.line() for i in self.items]
        for s in self.skipped:
            out.append(f"  ! 跳过 {s}")
        return "\n".join(out)


def _human(n: int) -> str:
    for unit, base in (("GB", 1 << 30), ("MB", 1 << 20), ("KB", 1 << 10)):
        if n >= base:
            return f"{n / base:.1f} {unit}"
    return f"{n} B"


def _dir_size(path: Path) -> tuple[int, int]:
    total = 0
    count = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
                count += 1
        except OSError:
            continue
    return total, count


def _older_than(day: str, days: int) -> bool:
    try:
        d = datetime.strptime(day, "%Y-%m-%d").date()
    except ValueError:
        return False
    return d < date.today() - timedelta(days=max(0, int(days)))


def _trace_root(root: Path | None = None) -> Path:
    env = os.environ.get("LCA_TRACE_DIR")
    if root is not None:
        return Path(root)
    return Path(env) if env else DATA_DIR / "traces"


def _memory_root(root: Path | None = None) -> Path:
    env = os.environ.get("LCA_MEMORY_DIR")
    if root is not None:
        return Path(root)
    return Path(env) if env else DATA_DIR / "memory"


# --------------------------------------------------------------------- 规划
def plan_traces(days: int = DEFAULT_TRACE_DAYS, *, root: Path | None = None,
                max_mb: int = 0) -> Plan:
    base = _trace_root(root)
    plan = Plan()
    if not base.exists():
        return plan

    day_dirs = []
    for p in sorted(base.iterdir()):
        if p.name == "index.jsonl":
            continue                  # 自家的索引文件，不是异常
        if not p.is_dir():
            plan.skipped.append(f"{p.name}（不是日期目录）")
            continue
        if not _DAY.match(p.name):
            plan.skipped.append(f"{p.name}（名字不像日期，不敢动）")
            continue
        day_dirs.append(p)

    today = date.today().isoformat()
    survivors = []
    for p in day_dirs:
        if p.name == today:
            plan.kept += 1          # 今天正在写，永远留着
            survivors.append(p)
            continue
        if _older_than(p.name, days):
            size, files = _dir_size(p)
            plan.items.append(Item(p, "trace_day", f"超过 {days} 天", size, files))
        else:
            plan.kept += 1
            survivors.append(p)

    # ② 按量兜底：还超标就从最旧的存活目录开始删（今天的除外）
    if max_mb > 0:
        limit = int(max_mb) << 20
        total = sum(_dir_size(p)[0] for p in survivors)
        for p in survivors:
            if total <= limit:
                break
            if p.name == today:
                continue
            size, files = _dir_size(p)
            plan.items.append(Item(p, "trace_day", f"总量超 {max_mb}MB，按最旧优先",
                                   size, files))
            plan.kept -= 1
            total -= size
    return plan


def _session_updated(path: Path) -> float:
    meta = path / "meta.json"
    if meta.exists():
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
            ts = str(raw.get("updated_at") or "")
            if ts:
                return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%S").timestamp()
        except (ValueError, OSError, json.JSONDecodeError):
            pass
    try:
        return max(p.stat().st_mtime for p in path.rglob("*") if p.is_file())
    except (OSError, ValueError):
        return time.time()


def plan_memory(days: int = DEFAULT_MEMORY_DAYS, *, root: Path | None = None,
                max_mb: int = 0) -> Plan:
    base = _memory_root(root)
    plan = Plan()
    if not base.exists():
        return plan

    cutoff = time.time() - max(0, int(days)) * 86400
    # 今天动过的会话永远留着：它很可能就是用户此刻正在用的那一场。
    # 少了这条保护，`--memory-days 0` 会把"现在这轮"连同元信息一起删掉。
    today_start = datetime.combine(date.today(), datetime.min.time()).timestamp()
    sessions = []
    for p in sorted(base.iterdir()):
        if not p.is_dir():
            plan.skipped.append(f"{p.name}（不是会话目录）")
            continue
        sessions.append((p, _session_updated(p)))

    survivors = []
    for p, ts in sessions:
        if ts < cutoff and ts < today_start:
            size, files = _dir_size(p)
            when = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
            plan.items.append(Item(p, "memory_session", f"最后活跃 {when}，超过 {days} 天",
                                   size, files))
        else:
            plan.kept += 1
            survivors.append((p, ts))

    if max_mb > 0:
        limit = int(max_mb) << 20
        total = sum(_dir_size(p)[0] for p, _ in survivors)
        for p, _ts in sorted(survivors, key=lambda x: x[1]):
            if total <= limit:
                break
            size, files = _dir_size(p)
            plan.items.append(Item(p, "memory_session", f"总量超 {max_mb}MB，按最旧优先",
                                   size, files))
            plan.kept -= 1
            total -= size
    return plan


def plan_sessions(days: int = DEFAULT_SESSION_DAYS, *, root: Path | None = None,
                  max_mb: int = 0) -> Plan:
    """输入层的去重历史（`.data/sessions/*.jsonl`）按最后写入时间轮转。

    它和 memory 不是一回事：这里只存归一化后的提问正文，没有摘要也没有 meta。
    脱敏在写入时做（`user_input/dedup.py`），轮转在这里做，避免长期留存。
    """
    base = Path(root) if root is not None else DATA_DIR / "sessions"
    plan = Plan()
    if not base.exists():
        return plan
    cutoff = time.time() - max(0, int(days)) * 86400
    today_start = datetime.combine(date.today(), datetime.min.time()).timestamp()
    survivors: list[tuple[Path, float, int]] = []
    for p in sorted(base.glob("*.jsonl")):
        try:
            ts = p.stat().st_mtime
            size = p.stat().st_size
        except OSError:
            continue
        if ts < cutoff and ts < today_start:
            when = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
            plan.items.append(Item(p, "session_file",
                                   f"最后写入 {when}，超过 {days} 天", size, 1))
        else:
            plan.kept += 1
            survivors.append((p, ts, size))
    if max_mb > 0:
        limit = int(max_mb) << 20
        total = sum(x[2] for x in survivors)
        for p, ts, size in sorted(survivors, key=lambda x: x[1]):
            if total <= limit:
                break
            plan.items.append(Item(p, "session_file", f"总量超 {max_mb}MB，按最旧优先",
                                   size, 1))
            plan.kept -= 1
            total -= size
    return plan


def plan(*, trace_days: int = DEFAULT_TRACE_DAYS, memory_days: int = DEFAULT_MEMORY_DAYS,
         session_days: int = 0, max_mb: int = 0,
         trace_root: Path | None = None,
         memory_root: Path | None = None,
         session_root: Path | None = None) -> Plan:
    """整份清理计划：trace / memory / sessions 合并，按路径排序，便于人工核对。

    `session_days=0` 是不清理——命令行会显式传 14；这样只测 trace/memory 的
    调用方不会被机器上真实的 sessions 目录影响。
    """
    a = plan_traces(trace_days, root=trace_root, max_mb=max_mb)
    b = plan_memory(memory_days, root=memory_root, max_mb=max_mb)
    c = plan_sessions(session_days, root=session_root, max_mb=max_mb) \
        if session_days > 0 else Plan()
    merged = Plan(items=a.items + b.items + c.items,
                  skipped=a.skipped + b.skipped + c.skipped,
                  kept=a.kept + b.kept + c.kept)
    merged.items.sort(key=lambda i: str(i.path))
    return merged


# --------------------------------------------------------------------- 执行
def apply(plan: Plan, *, on_trace_dir=None) -> tuple[int, int, list[str]]:
    """真删。返回 (删除项数, 释放字节, 失败说明)。

    `on_trace_dir(path)` 在删掉一个 trace 日目录前回调，用来裁 index.jsonl ——
    索引和文件必须一起动，否则查到的记录点进去是空的。
    """
    done = 0
    freed = 0
    errors: list[str] = []
    for item in plan.items:
        if item.kind == "trace_day":
            if on_trace_dir is not None:
                try:
                    on_trace_dir(item.path)
                except Exception as exc:      # noqa: BLE001  裁索引失败不影响删文件
                    errors.append(f"{item.path.name}: 裁索引失败 {exc}")
            try:
                shutil.rmtree(item.path)
                done += 1
                freed += item.size
            except OSError as exc:
                errors.append(f"{item.path}: {exc}")
            continue
        if item.kind == "memory_session":
            try:
                shutil.rmtree(item.path)
                done += 1
                freed += item.size
            except OSError as exc:
                errors.append(f"{item.path}: {exc}")
            continue
        if item.kind == "session_file":
            try:
                item.path.unlink()
                done += 1
                freed += item.size
            except OSError as exc:
                errors.append(f"{item.path}: {exc}")
            continue
        errors.append(f"{item.path}: 不认识的类型 {item.kind}")
    return done, freed, errors


def prune_index(root: Path, removed_days: list[str]) -> None:
    """把 index.jsonl 里属于被删日期的行去掉。

    用日期前缀判断而不是"逐个 trace_id 求存活集合"：日目录整块删掉之后，
    再想枚举存活 id 已经不可能了，只能靠 started 里的日期前缀。
    """
    path = Path(root) / "index.jsonl"
    if not path.exists() or not removed_days:
        return
    days = set(removed_days)
    kept: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            started = str(json.loads(line).get("started") or "")
        except json.JSONDecodeError:
            continue
        if started[:10] in days:
            continue
        kept.append(line)
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
