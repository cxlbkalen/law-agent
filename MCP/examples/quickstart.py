#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最小上手示例：不装任何第三方库，一个 MCPAtom + 文书查。

    python examples/quickstart.py              # 握手 + 列工具 + 一次检索
    python examples/quickstart.py tools        # 只看工具（不耗业务配额）
    python examples/quickstart.py "关键词"      # 检索指定关键词

正式 Key 走环境变量：set WSC_API_KEY=ws_xxx（Windows）/ export WSC_API_KEY=ws_xxx

要点：一个 endpoint = 一个 MCPAtom，构造不连网，`with` 结束自动关闭。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcpkit import MCPAtom  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wenshucha.json")


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None

    with MCPAtom.from_file(CONFIG) as atom:
        # 1) 握手：一次 initialize，之后复用连接（也没耗业务配额）
        print("已连接：%s  %s" % (atom.name, atom.connect()))

        # 2) 列工具（不耗业务配额），并渲染成提示词片段
        print("\n" + atom.prompt(header="工具箱"))
        if arg == "tools":
            return

        # 3) 检索：默认只取 2 条，省额度
        query = arg or "竞业限制 违约金"
        print("\n" + "=" * 60)
        print("检索：%s" % query)
        data = atom.call("search_judgments", {"q": query, "pageSize": 2, "year_from": 2022})

        print("命中 %s 条（本页 %d 条）" % (data.get("total"), len(data.get("results") or [])))
        for i, r in enumerate(data.get("results") or [], 1):
            print("\n%d. %s" % (i, r.get("title")))
            print("   %s | %s | %s" % (r.get("caseNo"), r.get("court"), r.get("date")))
            if r.get("referee_result"):
                print("   裁判结果：%s" % r["referee_result"][:120])

        # 4) 额度：文书查在响应里带回 _quota，顺手打出来
        quota = data.get("_quota") or {}
        if quota:
            print("\n[额度] 本机今日 %s/%s 次，全文 %s/%s 篇" % (
                quota.get("ip_used_today"), quota.get("ip_daily"),
                quota.get("ip_body_used_today"), quota.get("ip_body_daily")))

        # 5) 给 Agent 用的压缩文本形态（超长自动截断，顺手剔掉重复的 _coverage 元数据）
        text = atom.call_text("verify_case_number", {"caseNo": "（2021）京0108民初50899号"})
        print("\n" + "=" * 60 + "\n核验案号（call_text 形态）：\n" + text[:600])
        print("\n对比：上面这次检索返回的完整 JSON 是 %d 字符，"
              "已在 max_result_chars 之内不会截断" % len(json.dumps(data, ensure_ascii=False)))


if __name__ == "__main__":
    main()
