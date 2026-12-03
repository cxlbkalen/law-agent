# -*- coding: utf-8 -*-
"""提示词读取（按 mtime 缓存，改文件即生效）。

不直接复用 agent_context 的 PromptBook：那一层读的是它自己的 data/prompts，
两层的提示词生命周期不同（系统提示词改一次要全网重评，规划提示词可以随调）。
层间只走数据结构，不 import 对方的内部模块。
"""
from __future__ import annotations

import os
from pathlib import Path

PROMPT_DIR = Path(os.environ.get("LCA_PLAN_PROMPT_DIR")
                  or (Path(__file__).resolve().parent / "data" / "prompts"))

_MODES = ("knowledge", "case")


def _norm(mode: str) -> str:
    m = str(mode or "").strip().lower()
    return m if m in _MODES else "knowledge"


class Prompts:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or PROMPT_DIR)
        self._cache: dict[str, tuple[float, str]] = {}

    def read(self, name: str) -> str:
        path = self.root / name
        if not path.exists():
            raise FileNotFoundError(f"缺少提示词文件：{path}")
        mtime = path.stat().st_mtime
        hit = self._cache.get(name)
        if hit and hit[0] == mtime:
            return hit[1]
        text = path.read_text(encoding="utf-8").strip()
        self._cache[name] = (mtime, text)
        return text

    @property
    def plan(self) -> str:
        return self.read("plan.md")

    @property
    def verify(self) -> str:
        return self.read("verify.md")

    @property
    def synthesize(self) -> str:
        return self.read("synthesize.md")

    # ---- 咨询类型（科普 / 案件）：规划侧与答复侧各一套 ----
    def plan_for(self, mode: str) -> str:
        """规划提示词 + 本轮类型的追加约束。mode 非法时退回科普口径。"""
        return self.plan + "\n\n" + self.read(f"plan_{_norm(mode)}.md")

    def answer_for(self, mode: str) -> str:
        """答复形态约束，作为 extra 注入到上下文层。"""
        return self.read(f"answer_{_norm(mode)}.md")

    # ---- 对抗辩论三个角色（只有 debate 分支会读） ----
    @property
    def debate_advocate(self) -> str:
        return self.read("debate_advocate.md")

    @property
    def debate_challenger(self) -> str:
        return self.read("debate_challenger.md")

    @property
    def debate_judge(self) -> str:
        return self.read("debate_judge.md")
