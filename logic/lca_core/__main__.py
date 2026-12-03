# -*- coding: utf-8 -*-
"""`python -m lca_core` 的入口：全链路 trace 查看器。

为什么不写 `python -m lca_core.trace`：包在 import 时就会加载 `lca_core.trace`
（llm 客户端要用它埋点），再以脚本方式执行同一个模块，Python 会警告
"found in sys.modules" —— 能跑，但每次都在 stderr 里吐一行红字，很吵。
"""
from .trace import _cli

if __name__ == "__main__":
    raise SystemExit(_cli())
