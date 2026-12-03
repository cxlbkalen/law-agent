# -*- coding: utf-8 -*-
"""三个角色的模型调用：组装提示词 → 调模型 → 解析 JSON → 必要时重试。

这是辩论子系统里**唯一**允许 import `lca_core.llm` 的文件。
理由：其余模块（types / citations / converge / trigger）都是纯函数，
可以完全离线单测；把"会失败的那一层"圈在一个文件里，
测试就不用为了验证一条降档规则去启动一个假模型。

反 sycophancy 的三条措施都落在这一层：
1. **不传正方的 confidence**——`render_claim` 只给论点文本，不给自评分，
   否则反方会读到"对方很自信"而软化；
2. **温度更低**（反方 0.1 < 正方 0.3），抑制发散与趋同；
3. **可换模型**（`challenger_client`），同构模型容易写出对称的废话。

重试只重试一次，且只针对"解析失败"这种确定性可恢复的错误；
网络/鉴权错误直接上抛，由 graph 记成降级原因——重试一个 401 没有意义。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lca_core.llm import LLMError, parse_json_loose

from .citations import normalize_severity
from .types import (ATTACK_TYPES, Adjudication, Argument, Attack, Claim,
                    DisputedPoint, HitRef, Rebuttal, render_hits)

ADVOCATE_TOKENS = 2400      # 思考模型的推理也占预算，给足
# 反方原来给 2000，实测正好用满 2000 被截断 → JSON 不完整 → 解析失败 → 重试一次。
# 那 12.5 s 和 2000 token 全是白花的：不是模型不会写，是预算卡在它写到一半的地方。
# 截断的代价远高于给足预算——max_tokens 只是上限，没用到不花钱。
CHALLENGER_TOKENS = 2800
JUDGE_TOKENS = 2200

# 模型写歪 attack_type 时的就近映射（按关键词，先长后短）
_TYPE_HINTS = (
    ("法条适用", "法条适用错误"),
    ("适用错误", "法条适用错误"),
    ("条文错", "法条适用错误"),
    ("时效", "时效"),
    ("举证", "举证责任"),
    ("事实", "事实矛盾"),
    ("矛盾", "事实矛盾"),
    ("要件", "要件缺失"),
)

_NONE_WORDS = {"none", "无", "没有", "暂无", "n/a", "na", "-", "—"}


class RoleError(RuntimeError):
    """角色没产出可用结果。调用方据此决定降级，不再重试第二次。"""


@dataclass
class RoleOutcome:
    value: Any = None
    usage: dict = field(default_factory=dict)
    error: str = ""
    retries: int = 0

    @property
    def ok(self) -> bool:
        return self.value is not None and not self.error


# --------------------------------------------------------------------- 组装
def render_claim(claim: Claim | None) -> str:
    """把正方论证渲染给反方——**故意不含 confidence**。

    反方的任务是找漏洞，不是估量对方有多自信。把自评分传过去，
    反方会不自觉地"顺着自信程度调火力"，这正是趋同的来源之一。
    """
    if claim is None or not claim.arguments:
        return "（正方未给出有效论点）"
    lines = [f"立场：{claim.position or '（未写）'}", "论点："]
    for i, a in enumerate(claim.arguments):
        req = f"｜要件：{a.requirement}" if a.requirement else ""
        cid = f"｜引用：{a.cited_hit_id or '无'}"
        lines.append(f"[{i}] {a.text}{req}{cid}")
    return "\n".join(lines)


def render_attacks(rebuttal: Rebuttal | None) -> str:
    if rebuttal is None or not rebuttal.attacks:
        return "（反方没有留下有效攻击点）"
    lines = []
    for a in rebuttal.attacks:
        flag = "已核" if a.verified else "未核"
        lines.append(f"· [{a.severity}/{a.attack_type}/{flag}] 打论点[{a.target_argument_idx}]："
                     f"{a.reasoning}（引用 {a.cited_hit_id or '无'}）")
    return "\n".join(lines)


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def _base_user(inp_parts: dict[str, str]) -> str:
    return "\n\n".join(f"【{k}】\n{v}" for k, v in inp_parts.items() if v)


# --------------------------------------------------------------------- 解析
def parse_claim(data) -> Claim:
    """把模型给的对象洗成 Claim。空论点直接丢，不留空壳。"""
    if not isinstance(data, dict):
        raise RoleError("正方输出不是 JSON 对象")
    args: list[Argument] = []
    for raw in data.get("arguments") or []:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()
        if not text:
            continue
        args.append(Argument(
            text=text,
            cited_hit_id=str(raw.get("cited_hit_id") or "").strip(),
            requirement=str(raw.get("requirement") or "").strip(),
        ))
    try:
        conf = float(data.get("confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    return Claim(position=str(data.get("position") or "").strip(),
                 arguments=args, confidence=max(0.0, min(1.0, conf)))


def normalize_attack_type(value: str) -> str:
    v = str(value or "").strip()
    if v in ATTACK_TYPES:
        return v
    for hint, mapped in _TYPE_HINTS:
        if hint in v:
            return mapped
    return "要件缺失"


def parse_rebuttal(data) -> Rebuttal:
    if isinstance(data, list):
        data = {"attacks": data}
    if not isinstance(data, dict):
        raise RoleError("反方输出不是 JSON 对象")
    attacks: list[Attack] = []
    for raw in data.get("attacks") or []:
        if not isinstance(raw, dict):
            continue
        reasoning = str(raw.get("reasoning") or "").strip()
        if not reasoning:
            continue      # 没有理由的攻击点不可用：用户看不到它到底指什么
        try:
            idx = int(raw.get("target_argument_idx"))
        except (TypeError, ValueError):
            idx = -1      # 无法定位 → 交给闸门丢弃，而不是瞎挂到第 0 条上
        attacks.append(Attack(
            attack_type=normalize_attack_type(raw.get("attack_type")),
            target_argument_idx=idx,
            reasoning=reasoning,
            cited_hit_id=str(raw.get("cited_hit_id") or "").strip(),
            severity=normalize_severity(raw.get("severity")),
        ))
    return Rebuttal(attacks=attacks)


def _str_list(value) -> list[str]:
    if isinstance(value, str):
        value = [value]
    out = [str(x).strip() for x in (value or []) if str(x).strip()]
    return [x for x in out if x.lower() not in _NONE_WORDS]


def parse_adjudication(data) -> Adjudication:
    if not isinstance(data, dict):
        raise RoleError("裁判输出不是 JSON 对象")
    points: list[DisputedPoint] = []
    for raw in data.get("disputed_points") or []:
        if not isinstance(raw, dict):
            continue
        desc = str(raw.get("description") or "").strip()
        if not desc:
            continue
        ids = raw.get("cited_hit_ids")
        if isinstance(ids, str):
            ids = [ids]
        points.append(DisputedPoint(
            description=desc,
            advocate_view=str(raw.get("advocate_view") or "").strip(),
            challenger_view=str(raw.get("challenger_view") or "").strip(),
            cited_hit_ids=[str(x).strip() for x in (ids or []) if str(x).strip()],
            severity=normalize_severity(raw.get("severity")),
        ))
    level = str(data.get("confidence") or "").strip()
    if level not in ("高", "中", "低"):
        level = "中"          # 写歪了按中处理：既不奖励也不惩罚
    return Adjudication(agreed_facts=_str_list(data.get("agreed_facts")),
                        disputed_points=points, confidence=level,
                        unresolved=_str_list(data.get("unresolved")))


# --------------------------------------------------------------------- 调用
class Roles:
    def __init__(self, client, prompts, settings, *, challenger_client=None):
        self.client = client
        self.challenger = challenger_client or client
        self.prompts = prompts
        self.settings = settings

    # ------------------------------------------------------------------
    def advocate(self, question: str, hits: list[HitRef],
                 context_summary: str = "") -> RoleOutcome:
        user = _base_user({
            "用户问题": question,
            "可用法条": render_hits(hits),
            "案情摘要": context_summary or "（无）",
        })
        return self._run(self.prompts.debate_advocate, user,
                         parse_claim, self.client,
                         temperature=self.settings.debate_advocate_temperature,
                         max_tokens=ADVOCATE_TOKENS, role="advocate")

    def challenge(self, question: str, hits: list[HitRef],
                  claim: Claim | None) -> RoleOutcome:
        user = _base_user({
            "用户问题": question,
            "可用法条": render_hits(hits),
            "正方论点": render_claim(claim),
        })
        return self._run(self.prompts.debate_challenger, user,
                         parse_rebuttal, self.challenger,
                         temperature=self.settings.debate_challenger_temperature,
                         max_tokens=CHALLENGER_TOKENS, role="challenge")

    def judge(self, question: str, hits: list[HitRef], claim: Claim | None,
              rebuttal: Rebuttal | None) -> RoleOutcome:
        user = _base_user({
            "用户问题": question,
            "可用法条": render_hits(hits),
            "正方论点": render_claim(claim),
            "反方攻击": render_attacks(rebuttal),
        })
        return self._run(self.prompts.debate_judge, user,
                         parse_adjudication, self.client,
                         temperature=self.settings.debate_judge_temperature,
                         max_tokens=JUDGE_TOKENS, role="judge")

    # ------------------------------------------------------------------
    def _run(self, system: str, user: str, parser, client, *,
             temperature: float, max_tokens: int, role: str) -> RoleOutcome:
        if client is None:
            return RoleOutcome(error=f"{role}: 没有可用模型")
        attempts = 2 if self.settings.debate_retry_once_on_schema_error else 1
        usage: dict = {}
        error = ""
        for i in range(attempts):
            try:
                msg = client.complete(_messages(system, user), temperature=temperature,
                                      max_tokens=max_tokens, json_mode=True)
            except LLMError as exc:
                # 网络/鉴权/配额：重试同一个错误没有意义，直接交给上层降级
                return RoleOutcome(usage=usage, error=f"{role}: {exc}", retries=i)
            _merge_usage(usage, msg.get("_usage"))
            try:
                value = parser(parse_json_loose(msg.get("content") or ""))
            except (RoleError, LLMError, ValueError, TypeError) as exc:
                error = f"{role}: 解析失败 {type(exc).__name__}: {exc}"
                continue
            return RoleOutcome(value=value, usage=usage, error="", retries=i)
        return RoleOutcome(usage=usage, error=error, retries=attempts - 1)


def _merge_usage(total: dict, usage) -> None:
    for k, v in (usage or {}).items():
        if isinstance(v, int):
            total[k] = int(total.get(k) or 0) + v
