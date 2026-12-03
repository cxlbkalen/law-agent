# -*- coding: utf-8 -*-
"""配置：.env 解析、模型端点、路径。

优先级：进程环境变量 > .env 文件 > 代码默认值。
不引入 python-dotenv，自己解析三十行，避免为一个 KEY=VALUE 加依赖。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]          # .../logic
ENV_FILE = Path(os.environ.get("LCA_ENV_FILE") or (REPO_ROOT / ".env"))
DATA_DIR = Path(os.environ.get("LCA_DATA_DIR") or (REPO_ROOT / ".data"))
# 安全层词表跟着输入层走：它服务的是"能进来什么"，换一层就不适用
GUARD_DIR = Path(os.environ.get("LCA_GUARD_DIR")
                 or (REPO_ROOT / "user_input" / "data" / "safety"))

# 单次输入允许携带的附件数量与单文件大小上限（0 表示不限制）
MAX_ATTACHMENTS = int(os.environ.get("LCA_MAX_ATTACHMENTS", "10"))
MAX_ATTACHMENT_MB = float(os.environ.get("LCA_MAX_ATTACHMENT_MB", "30"))

# 对抗辩论的触发白名单：只有"要评断"的问题才值得三个 Agent 互相拆一遍。
# 用白名单而不是黑名单——黑名单漏一个就多烧三倍 token。
DEFAULT_DEBATE_TASK_TYPES = ("争议焦点分析", "胜诉概率评估", "风险提示")

# 裁判不许出现的话。这是产品红线不是文案偏好：法律咨询给出"胜诉率"等于给出承诺。
DEFAULT_DEBATE_BANNED = ("胜诉率", "赢面", "胜算", "一定胜诉", "必胜", "大概率会赢",
                         "谁对谁错", "谁更有理", "必输")


def load_env(path: Path = ENV_FILE, override: bool = False) -> dict:
    """极简 .env 解析：支持 # 注释、export 前缀、引号包裹、行尾注释。"""
    loaded: dict[str, str] = {}
    if not path or not Path(path).exists():
        return loaded
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        loaded[key] = val
        if override or key not in os.environ:
            os.environ[key] = val
    return loaded


@dataclass
class ModelConfig:
    """OpenAI 兼容端点（DeepSeek / Qwen / GLM / vLLM 均可）。"""

    api_key: str = ""
    base_url: str = ""
    model: str = ""
    timeout: float = 120.0
    max_retries: int = 2
    temperature: float = 0.0
    # 思考模型的推理 token 也算在 completion 里，所以要留足。
    # 4096 实测不够：一次胜诉评估类问题的最终答复写到 5229 字，正好撞上限被硬截断，
    # 交出去的是半句话。截断比慢严重得多——用户看到的是一份断掉的法律意见。
    max_tokens: int = 6144
    json_mode: bool = True          # 端点是否支持 response_format=json_object
    thinking: bool = False          # 是否思考型模型（会先输出 reasoning_content）

    @property
    def usable(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)


@dataclass
class Settings:
    chat: ModelConfig
    vision: ModelConfig | None
    session_dir: Path
    guard_dir: Path
    # 安全策略：不再有词面直拦，全部由模型判意图；词表只负责"把哪句话送去判"
    guard_enabled: bool = True
    judge_enabled: bool = True            # 大模型意图判定总开关
    guard_mode: str = "always"            # always=逐句全审 / signals=只审命中信号词的句子
    judge_max_sentences: int = 16         # 单轮最多送审句数
    judge_max_chars: int = 6000           # 单轮送审正文的字符预算（超出的句子不送）
    judge_confidence: float = 0.55        # 低于此置信度的 block 降级为 review
    degraded_mode: str = "fail_open"      # 模型不可用时 fail_open / fail_closed
    guard_cache_size: int = 4096
    # 领域判定：与法律无关的问题在输入层直接拒。
    # 不额外花一次调用——它是逐句意图判定的第六个类别（off_topic），
    # 和内容安全共享同一批句子、同一份 JSON。
    domain_gate: bool = True
    domain_threshold: float = 0.75        # off_topic 置信度下限，低于此值放行
    # 去重阈值
    dedup_near_hamming: int = 3           # SimHash 汉明距离 <= 该值视为近似重复
    dedup_near_overlap: float = 0.78      # 字二元组重叠系数 >= 该值视为近似重复
    dedup_history_turns: int = 50         # 跨轮比对时回看的历史轮数
    dedup_min_chars: int = 12             # 短于此长度不做近似重复判定
    # 图片
    vision_max_pdf_pages: int = 3         # 扫描件最多转写前 N 页
    vision_max_image_mb: float = 8.0
    # 附件上限
    max_attachments: int = 10
    max_attachment_mb: float = 30.0
    # 上下文层（agent_context）
    memory_dir: Path | None = None        # 长期记忆存档根目录
    context_keep_recent: int = 5          # 最近 N 轮完整保留（含工具往返），之前压缩成摘要
    context_summary_max_chars: int = 1200 # 注入上下文的分段摘要总预算；超了就把旧段合并
    context_summary_segment_chars: int = 500  # 单段摘要的目标长度（每压缩一次新增一段）
    context_max_rag_chars: int = 8000      # 本轮 RAG 正文上限；0=不截断
    context_tool_rounds: int = 3          # 单轮最多几轮工具调用
    context_tool_result_chars: int = 6000 # 单条工具返回回灌上限
    context_replay_tool_chars: int = 1200 # 回放历史轮次时，单条工具结果的裁剪上限
    # 路由级生成预算。实测 6144 对所有问题一刀切，强实体题也要等长推理。
    final_max_tokens: int = 3072
    strong_max_tokens: int = 2048
    # 子任务的输出预算。子任务只要"要点式结论"，不需要完整答复；
    # 但推理 token 也吃这个预算，给到 1200 以下会出现"只剩思考、正文为空"。
    # 1800 与 planner 同一档：既不截断思考，也不会放任它写成长文。
    task_max_tokens: int = 1800
    # 单场景直答：一个问题只含一个争议场景时，跳过"规划→多任务→汇总"三段串行生成，
    # 直接「一次检索 + 一次生成」出答复。实测把 4 任务 7 次调用压到 1 次。
    # LCA_SOLO_ROUTE=0 可关闭（A/B 对照）。
    solo_route: bool = True
    solo_max_hits: int = 6
    # 对抗辩论子图（orchestration.debate）
    debate_enabled: bool = True
    debate_task_types: tuple[str, ...] = DEFAULT_DEBATE_TASK_TYPES
    debate_min_hits: int = 2              # 命中少于两条两边都没 grounding，禁止辩论
    debate_min_attacks: int = 3           # 反方攻击点下限，不足则重试一次
    debate_max_dropped_attacks: int = 2   # 丢弃攻击点超过该数即判降级
    debate_min_budget_tokens: int = 6000  # 剩余预算低于该数不进入辩论
    debate_advocate_temperature: float = 0.3
    debate_challenger_temperature: float = 0.1
    debate_judge_temperature: float = 0.1
    debate_max_disputed_points: int = 5
    # 角色输出不合 schema 时是否重试一次。
    # 默认关：实测反方那次失败是 **token 预算截断**（正好用满 2000），
    # 重试等于把同一次失败按原样再付一遍钱（12.5 s / 2000 token），还多半照样失败。
    # 根因在预算和输出形状，应该在提示词侧解决，而不是靠重试掩盖。
    debate_retry_once_on_schema_error: bool = False
    debate_banned_phrases: tuple[str, ...] = DEFAULT_DEBATE_BANNED
    debate_answer_citation_check: bool = True   # 出口终检：答案里的条号必须能映射回 Hit
    # 全量出口检：不止辩论轮，所有答复里的"《法规》第N条"都要能映射回本轮命中。
    # 法律场景里编条号是硬伤，宁可多一句"建议咨询律师"，不可少一句免责。
    answer_citation_check: bool = True
    # 单轮 token 预算（用于"剩余预算够不够再辩一轮"的判断；0 表示不限）
    token_budget: int = 40000
    # 单轮延迟预算（毫秒）。token 预算管"花多少钱"，这条管"用户等多久"。
    #
    # 默认值来自**实测**（deepseek-flash + 本地 LAW_RAG）：
    #   单任务执行 10–20s、规划 10–20s、校验 10–20s、汇总 15–25s，
    #   一次完整问答 96–125s；开辩论再加 45–60s（三个角色串行）。
    # 早期这里写的是 15s——听起来像 C 端该有的体验，实际结果是**每一步都被判超预算**，
    # 辩论分支在真实链路上从未触发过。预算必须写成"实测值 + 余量"，
    # 否则它不是预算，是一张永远兑不了的支票。
    # 它是**软目标**：超了只打 `latency_over` 标记，不会中断流程。
    latency_budget_ms: int = 300000
    # 剩余时间不够跑完一次辩论（三个角色串行，实测 45–60s）就不开，
    # 避免用户多等一分钟只拿到半份结果
    debate_min_latency_ms: int = 50000
    # 剩余时间不够跑完一轮（执行 + 校验）就不再重试
    min_round_latency_ms: int = 40000
    # 规划完成后先一次性把要检索的查询跑掉（能并发就并发），执行阶段直接命中缓存
    prefetch_rag: bool = True
    # 查询增强：伤情/斗殴等主题强制补法律实体，未指定地域时收敛到全国性法律。
    # 关掉可做 A/B 对照（LCA_QUERY_ENHANCE=0），Retriever 自己读环境变量。
    query_enhance: bool = True
    # 校验模式：
    #   auto （默认）规则先判。判"全部完成"就零模型调用直接收口；
    #                只有判"有未完成"才叫模型复核一次——坏轮次才付钱。
    #   rules        纯规则，永不调模型。判定更粗，但绝不会因为"看起来差不多"放过空话。
    #   model        每次都独立模型调用，判断最细，也最贵（实测一次 12–44 s）。
    #
    # 为什么要改默认：实测 verify 的输出 74–92% 是推理 token，
    # tx-005 花 43.8 s / 3300 个推理 token，只为回答"任务做完没有"。
    # 这个判断本来就该由可观察事实给出。
    verify_mode: str = "auto"
    # 一批里最多并发执行几个任务。1 = 退回串行。
    # 并发只发生在模型调用上，检索始终在主线程串行（通常命中预取缓存）。
    task_parallel: int = 3

    def to_public_dict(self) -> dict:
        """可安全打印的配置快照（不含密钥）。"""
        def mask(m: ModelConfig | None):
            if not m:
                return None
            return {"model": m.model, "base_url": m.base_url,
                    "api_key": "***" if m.api_key else "",
                    "max_tokens": m.max_tokens, "json_mode": m.json_mode,
                    "thinking": m.thinking}
        return {
            "chat": mask(self.chat),
            "vision": mask(self.vision),
            "session_dir": str(self.session_dir),
            "guard_dir": str(self.guard_dir),
            "guard_enabled": self.guard_enabled,
            "guard_mode": self.guard_mode,
            "judge_enabled": self.judge_enabled,
            "degraded_mode": self.degraded_mode,
            "domain": {"enabled": self.domain_gate,
                       "threshold": self.domain_threshold},
            "debate": {"enabled": self.debate_enabled,
                       "task_types": list(self.debate_task_types),
                       "min_hits": self.debate_min_hits,
                       "min_budget_tokens": self.debate_min_budget_tokens},
            "answer_citation_check": self.answer_citation_check,
        }


def _env(*names: str, default: str = "") -> str:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v.strip()
    return default


def _looks_thinking(model: str) -> bool:
    """从名字猜是不是思考型模型（只用于展示与提示，不影响请求参数）。

    deepseek-flash / deepseek-reasoner / r1 都属这一类：先输出 reasoning_content，
    再输出 content，推理 token 计入 max_tokens。
    """
    m = (model or "").lower()
    return any(k in m for k in ("flash", "reason", "think", "r1"))


def build_settings(env_file: Path = ENV_FILE, **overrides) -> Settings:
    load_env(env_file)

    model_name = _env("MODEL_NAME", "LLM_MODEL", default="deepseek-flash")
    thinking_env = _env("LLM_THINKING")
    chat = ModelConfig(
        api_key=_env("OPENAI_API_KEY", "LLM_API_KEY", "DEEPSEEK_API_KEY"),
        base_url=_env("BASE_URL", "OPENAI_BASE_URL", "LLM_BASE_URL",
                      default="https://api.deepseek.com/v1"),
        model=model_name,
        temperature=float(_env("LLM_TEMPERATURE", default="0") or 0),
        max_tokens=int(_env("LLM_MAX_TOKENS", default="6144") or 6144),
        json_mode=_env("LLM_JSON_MODE", default="1") not in ("0", "false", "False"),
        thinking=(thinking_env in ("1", "true", "True")) if thinking_env
                 else _looks_thinking(model_name),
    )

    # 视觉端点独立配置：可以不配，配了才走图像理解。未配时图片走降级分支。
    vision_model = _env("VISION_MODEL")
    vision = None
    if vision_model:
        vision_same = _env("VISION_SAME_AS_CHAT", default="0") in ("1", "true", "True")
        vision = ModelConfig(
            api_key=_env("VISION_API_KEY") or (chat.api_key if vision_same else ""),
            base_url=_env("VISION_BASE_URL") or (chat.base_url if vision_same else ""),
            model=vision_model,
            timeout=float(_env("VISION_TIMEOUT", default="180") or 180),
            max_retries=int(_env("VISION_MAX_RETRIES", default="1") or 1),
            temperature=0.0,
            max_tokens=int(_env("VISION_MAX_TOKENS", default="2048") or 2048),
            json_mode=_env("VISION_JSON_MODE", default="1") not in ("0", "false", "False"),
        )

    s = Settings(
        chat=chat,
        vision=vision,
        session_dir=DATA_DIR / "sessions",
        guard_dir=GUARD_DIR,
        memory_dir=Path(os.environ.get("LCA_MEMORY_DIR") or (DATA_DIR / "memory")),
        max_attachments=MAX_ATTACHMENTS,
        max_attachment_mb=MAX_ATTACHMENT_MB,
        vision_max_image_mb=float(os.environ.get("LCA_VISION_MAX_IMAGE_MB", "8") or 8),
        vision_max_pdf_pages=int(os.environ.get("LCA_VISION_MAX_PDF_PAGES", "3") or 3),
    )
    s = _apply_env_overrides(s)
    for k, v in overrides.items():
        setattr(s, k, v)
    s.session_dir.mkdir(parents=True, exist_ok=True)
    return s


def _apply_env_overrides(s: Settings) -> Settings:
    if _env("LCA_GUARD_ENABLED", default="1") in ("0", "false", "False"):
        s.guard_enabled = False
    if _env("LCA_JUDGE", "LCA_SOFT_JUDGE", default="1") in ("0", "false", "False"):
        s.judge_enabled = False
    mode = _env("LCA_GUARD_MODE", default="").lower()
    if mode in ("always", "signals"):
        s.guard_mode = mode
    deg = _env("LCA_GUARD_DEGRADED", default="").lower()
    if deg in ("fail_open", "fail_closed"):
        s.degraded_mode = deg
    if _env("LCA_DOMAIN_GATE", default="1") in ("0", "false", "False", "off", "no"):
        s.domain_gate = False
    v = _env("LCA_DOMAIN_THRESHOLD")
    if v:
        try:
            s.domain_threshold = max(0.0, min(1.0, float(v)))
        except ValueError:
            pass
    s.judge_confidence = float(_env("LCA_JUDGE_CONF", "LCA_SOFT_CONF",
                                    default=str(s.judge_confidence)) or s.judge_confidence)
    s.judge_max_sentences = int(_env("LCA_JUDGE_SENTENCES",
                                     default=str(s.judge_max_sentences)) or s.judge_max_sentences)
    s.judge_max_chars = int(_env("LCA_JUDGE_CHARS",
                                 default=str(s.judge_max_chars)) or s.judge_max_chars)
    s.dedup_near_hamming = int(_env("LCA_DEDUP_HAMMING", default=str(s.dedup_near_hamming)) or s.dedup_near_hamming)
    s.dedup_near_overlap = float(_env("LCA_DEDUP_OVERLAP", default=str(s.dedup_near_overlap)) or s.dedup_near_overlap)
    if _env("LCA_CTX_KEEP"):
        s.context_keep_recent = int(_env("LCA_CTX_KEEP"))
    if _env("LCA_CTX_SUMMARY_CHARS"):
        s.context_summary_max_chars = int(_env("LCA_CTX_SUMMARY_CHARS"))
    if _env("LCA_CTX_SUMMARY_SEGMENT_CHARS"):
        s.context_summary_segment_chars = int(_env("LCA_CTX_SUMMARY_SEGMENT_CHARS"))
    if _env("LCA_CTX_REPLAY_TOOL_CHARS"):
        s.context_replay_tool_chars = int(_env("LCA_CTX_REPLAY_TOOL_CHARS"))
    if _env("LCA_CTX_MAX_RAG"):
        s.context_max_rag_chars = int(_env("LCA_CTX_MAX_RAG"))
    if _env("LCA_CTX_TOOL_ROUNDS"):
        s.context_tool_rounds = int(_env("LCA_CTX_TOOL_ROUNDS"))
    if _env("LCA_CTX_TOOL_RESULT_CHARS"):
        s.context_tool_result_chars = int(_env("LCA_CTX_TOOL_RESULT_CHARS"))
    _apply_debate_env(s)
    return s


def _apply_debate_env(s: Settings) -> None:
    """辩论开关与阈值。都写成环境变量，便于按用户等级/客单价临时调。"""
    def flag(name: str, cur: bool) -> bool:
        v = _env(name).lower()
        if v in ("0", "false", "off", "no"):
            return False
        if v in ("1", "true", "on", "yes"):
            return True
        return cur

    s.debate_enabled = flag("LCA_DEBATE", s.debate_enabled)
    s.debate_retry_once_on_schema_error = flag(
        "LCA_DEBATE_RETRY", s.debate_retry_once_on_schema_error)
    s.debate_answer_citation_check = flag(
        "LCA_DEBATE_ANSWER_CHECK", s.debate_answer_citation_check)
    s.answer_citation_check = flag("LCA_ANSWER_CHECK", s.answer_citation_check)
    s.prefetch_rag = flag("LCA_PREFETCH_RAG", s.prefetch_rag)
    s.solo_route = flag("LCA_SOLO_ROUTE", s.solo_route)
    s.query_enhance = flag("LCA_QUERY_ENHANCE", s.query_enhance)
    v = _env("LCA_VERIFY_MODE").lower()
    if v in ("model", "rules", "auto"):
        s.verify_mode = v
    v = _env("LCA_TASK_PARALLEL")
    if v:
        try:
            s.task_parallel = max(1, int(v))
        except ValueError:
            pass

    for env_name, attr in (("LCA_DEBATE_MIN_HITS", "debate_min_hits"),
                           ("LCA_DEBATE_MIN_ATTACKS", "debate_min_attacks"),
                           ("LCA_DEBATE_MAX_DROPPED", "debate_max_dropped_attacks"),
                           ("LCA_DEBATE_MIN_BUDGET", "debate_min_budget_tokens"),
                           ("LCA_DEBATE_MAX_POINTS", "debate_max_disputed_points"),
                           ("LCA_DEBATE_ADVOCATE_TEMP", "debate_advocate_temperature"),
                           ("LCA_DEBATE_CHALLENGER_TEMP", "debate_challenger_temperature"),
                           ("LCA_DEBATE_JUDGE_TEMP", "debate_judge_temperature"),
                           ("LCA_TOKEN_BUDGET", "token_budget"),
                           ("LCA_LATENCY_BUDGET_MS", "latency_budget_ms"),
                           ("LCA_DEBATE_MIN_LATENCY_MS", "debate_min_latency_ms"),
                           ("LCA_MIN_ROUND_LATENCY_MS", "min_round_latency_ms"),
                           ("LCA_FINAL_MAX_TOKENS", "final_max_tokens"),
                           ("LCA_STRONG_MAX_TOKENS", "strong_max_tokens"),
                           ("LCA_TASK_MAX_TOKENS", "task_max_tokens"),
                           ("LCA_SOLO_MAX_HITS", "solo_max_hits")):
        v = _env(env_name)
        if v:
            try:
                setattr(s, attr, type(getattr(s, attr))(v))
            except (TypeError, ValueError):
                pass

    types = _env("LCA_DEBATE_TASK_TYPES")
    if types:
        s.debate_task_types = tuple(t.strip() for t in types.split(",") if t.strip())
    banned = _env("LCA_DEBATE_BANNED")
    if banned:
        s.debate_banned_phrases = tuple(t.strip() for t in banned.split(",") if t.strip())


_cached: Settings | None = None


def get_settings(refresh: bool = False) -> Settings:
    global _cached
    if _cached is None or refresh:
        _cached = build_settings()
    return _cached
