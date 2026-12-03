#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原子 client 的四种接法 —— 同一个 MCPAtom，挂到不同形状的图里。

    python examples/atom_agent.py            # 看结构 + 工具声明（不耗业务配额）
    python examples/atom_agent.py --call     # 顺带真调一次（耗 1 次配额）
    python examples/atom_agent.py --agent    # 跑真实 ReAct Agent（需要 OPENAI_API_KEY）

四种接法
  ① 不用框架：atom.call_text(...)
  ② 整包挂载：create_react_agent(llm, atom.tools())
  ③ 只挂一个工具：atom.tool("verify_case_no") 混进你自己的工具里
  ④ 两个分支并行：atom.clone() 各给一个分支，互不抢 session
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcpkit import MCPAtom, MCPError  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wenshucha.json")


def make_atom():
    """一个 endpoint 一个实例。这里从配置读，也可以 MCPAtom("https://.../mcp", headers={...})。"""
    return MCPAtom.from_file(CONFIG)


# ---------------------------------------------------------------- ① 不用框架
def demo_plain(atom, do_call=False):
    print("\n① 不用框架")
    print("  服务名：%s（从 endpoint 猜的）" % atom.name)
    print("  工具数：%d → %s" % (len(atom.list_tools()), [t["name"] for t in atom.list_tools()]))
    print("  提示词片段：\n    " + atom.prompt().splitlines()[1][:100] + "…")
    if do_call:
        try:
            text = atom.call_text("verify_case_number", {"caseNo": "（2021）京0108民初50899号"})
            print("  调用结果：%s" % text.replace("\n", " ")[:160])
        except MCPError as e:
            print("  调用失败：[%s] %s" % (e.code, e))


# ------------------------------------------------------------ ② 整包挂载
def demo_pack(atom):
    print("\n② 整包挂载（create_react_agent / ToolNode 都吃这个 list）")
    tools = atom.tools(name_prefix="law_")     # 加前缀，避免和宿主已有工具撞名
    for t in tools:
        print("  - %-24s ← %s" % (t.name, t.metadata.get("mcp_tool")))


# -------------------------------------------------------- ③ 只挂一个工具
def demo_single(atom):
    print("\n③ 只挂一个工具（最细粒度）")
    from langchain_core.tools import tool as lc_tool

    @lc_tool
    def my_calc(a: int, b: int) -> int:
        """本地加法，和 MCP 无关"""
        return a + b

    verify = atom.tool("verify_case_number")   # ← 单个 MCP 工具
    print("  混合工具箱：%s" % [t.name for t in (my_calc, verify)])

    # 放进最小图里验证：MCP 工具与本地工具可以同居一个 ToolNode
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([my_calc, verify]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    print("  图已编译：START → tools → END（%d 个工具同居一个节点）" % 2)


# ------------------------------------------------------- ④ 并行两个分支
async def demo_parallel(atom):
    print("\n④ 并行分支各用一个 clone（互不共享 session）")
    a1, a2 = atom.clone(), atom.clone()
    try:
        print("  分支 A：%s / 分支 B：%s" % (a1.name, a2.name))
        print("  各自独立：%s" % (a1.client is not a2.client))
        # 真正并发时这里可以直接 gather，额度允许再加
        # results = await asyncio.gather(
        #     a1.acall_text("search_judgments", {"q": "竞业限制", "pageSize": 2}),
        #     a2.acall_text("search_judgments", {"q": "违约金酌减", "pageSize": 2}),
        # )
    finally:
        a1.close()
        a2.close()


# --------------------------------------------------------------- 真实 Agent
def demo_agent(atom):
    print("\n⑤ 真实 ReAct Agent")
    if not os.environ.get("OPENAI_API_KEY"):
        print("  跳过：未设置 OPENAI_API_KEY")
        return
    from langchain_openai import ChatOpenAI
    from langgraph.prebuilt import create_react_agent

    agent = create_react_agent(
        ChatOpenAI(model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                   base_url=os.environ.get("OPENAI_BASE_URL") or None, temperature=0),
        atom.tools(),
        prompt="你是法律检索助手，引用案号前先用 verify_case_number 核验。\n\n" + atom.prompt(desc_limit=400),
    )
    out = agent.invoke({"messages": [("user", "2023 年北京竞业限制违约金酌减的案例，举一个")]})
    print("  回答：%s" % str(out["messages"][-1].content)[:300])


def main():
    atom = make_atom()
    try:
        demo_plain(atom, do_call="--call" in sys.argv)
        if "--agent" not in sys.argv:
            demo_pack(atom)
            demo_single(atom)
            asyncio.run(demo_parallel(atom))
        demo_agent(atom)
    finally:
        atom.close()


if __name__ == "__main__":
    main()
