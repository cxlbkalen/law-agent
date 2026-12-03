#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把文书查接入 LangGraph ReAct Agent（最小可跑版本）。

依赖
    pip install langgraph langchain-core langchain-openai

环境变量
    OPENAI_API_KEY    必填（或用兼容 OpenAI 协议的国产网关）
    OPENAI_BASE_URL   可选，如 https://api.deepseek.com/v1
    OPENAI_MODEL      可选，默认 gpt-4o-mini
    WSC_API_KEY       可选，不填就用公开测试 Key（每 IP 每天 20 次）

运行
    python examples/langgraph_agent.py
    python examples/langgraph_agent.py "帮我找 2023 年北京竞业限制违约金被酌减的案例"

Agent 结构
    START → agent(LLM 决策) → tools(MCP 工具) → agent → … → END
    工具本身是 StructuredTool，同时带 func / coroutine，同步图、异步图都能用。
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcpkit import MCPAtom  # noqa: E402
from mcpkit.langgraph_adapter import LANGCHAIN_AVAILABLE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "wenshucha.json")

SYSTEM = """你是中国法律检索助手，回答必须建立在检索到的真实判决之上，不得凭记忆编造案号或判词。

工作要求：
1. 先用 search_judgments 检索，再根据案号用 get_judgment 取全文核对关键表述。
2. 引用案号前先调 verify_case_number；引用判词前先调 verify_quote。
3. 如果检索不到，直接说「库内未检索到」，不要说「可能」「大概」。
4. 回答里每个结论后面用括号标注来源案号。

可用工具：
{tools}"""

QUESTION = "帮我找 2023 年北京地区竞业限制违约金被法院酌减的案例，并说明酌减的裁判理由。"
MAX_ROUNDS = 6


def check_env():
    if not LANGCHAIN_AVAILABLE:
        sys.exit("缺少依赖，请先安装：pip install langgraph langchain-core langchain-openai")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("请先设置 OPENAI_API_KEY（若用兼容网关，同时设 OPENAI_BASE_URL）")


def build_agent():
    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent

    atom = MCPAtom.from_file(CONFIG)
    tools = atom.tools(result_mode="text")

    llm = ChatOpenAI(
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
        temperature=0,
        timeout=120,
    )
    prompt = SYSTEM.format(tools=atom.prompt(desc_limit=500))
    return create_react_agent(llm, tools, prompt=prompt), atom, tools


def show(result, tools):
    """打印每轮工具调用与最终回答，便于排查模型是否乱调工具。"""
    by_name = {t.name: t for t in tools}
    round_no = 0
    for msg in result.get("messages") or []:
        kind = getattr(msg, "type", "")
        if kind == "ai" and getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                round_no += 1
                meta = (by_name.get(call["name"]).metadata if call["name"] in by_name else {}) or {}
                print("\n[第 %d 次工具调用] %s → %s" % (
                    round_no, call["name"], meta.get("mcp_tool", "?")))
                print("  参数：%s" % call.get("args"))
        elif kind == "tool":
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            print("  结果：%s" % text[:300].replace("\n", " "))
        elif kind == "ai" and not getattr(msg, "tool_calls", None):
            print("\n" + "=" * 60 + "\n最终回答：\n" + str(msg.content))


async def main():
    check_env()
    question = sys.argv[1] if len(sys.argv) > 1 else QUESTION
    agent, hub, tools = build_agent()
    try:
        print("问题：%s\n已挂载工具：%s" % (question, ", ".join(t.name for t in tools)))
        result = await agent.ainvoke(
            {"messages": [("user", question)]},
            config={"recursion_limit": MAX_ROUNDS * 2 + 2},
        )
        show(result, tools)
    finally:
        atom.close()


if __name__ == "__main__":
    asyncio.run(main())
