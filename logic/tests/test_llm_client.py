# -*- coding: utf-8 -*-
"""LLM 客户端的行为测试（不联网，httpx 全部打桩）。

锁住的是"换了端点/模型就会炸"的那几处方言适配：
    1. reasoning_content 不能回传（思考模型）；
    2. 推理 token 吃预算 → 正文为空且被截断时自动翻倍重试；
    3. 思考模式不支持 tool_choice=required；
    4. tools 与 response_format 互斥；
    5. 提示词里没有 "json" 时不能带 json_object（DeepSeek 会 400）。
"""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# 测试一律离线：真实模型客户端建不出来（注入打桩 client 不受影响）
os.environ.setdefault("LCA_OFFLINE", "1")

from lca_core.config import ModelConfig                        # noqa: E402
from lca_core.llm import ChatClient, LLMError, parse_json_loose  # noqa: E402


class StubResponse:
    def __init__(self, code: int, data: dict):
        self.status_code = code
        self._data = data
        self.text = json.dumps(data, ensure_ascii=False)

    def json(self):
        return self._data


def reply(content="", *, tool_calls=None, finish="stop", reasoning=None):
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {"choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}


class StubHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.payloads: list[dict] = []

    def post(self, url, json=None):        # noqa: A002  与 httpx 签名一致
        # 深拷贝：客户端会复用并改写同一个 payload（比如失败后加预算重试），
        # 存引用会让第一次请求的记录被后来的改写覆盖
        self.payloads.append(copy.deepcopy(json))
        r = self.responses.pop(0)
        return r if isinstance(r, StubResponse) else StubResponse(200, r)


def make_client(responses, **cfg_kw) -> tuple[ChatClient, StubHTTP]:
    cfg = ModelConfig(api_key="k", base_url="https://x/v1", model="deepseek-flash",
                      max_retries=0, timeout=5.0, **cfg_kw)
    stub = StubHTTP(responses)
    return ChatClient(cfg, client=stub), stub


class TestThinkingModel(unittest.TestCase):
    def test_reasoning_content_not_sent_back(self):
        client, stub = make_client([reply("收到", reasoning="先想一下……", finish="stop")])
        msgs = [{"role": "user", "content": "hi"}]
        msg = client.complete(msgs)
        self.assertEqual(msg["content"], "收到")
        self.assertEqual(msg["_reasoning"], "先想一下……")

        # 把返回的消息（含推理）塞回历史再发一次，payload 里必须已被清掉
        client2, stub2 = make_client([reply("第二答", reasoning="又想了想")])
        client2.complete([{"role": "user", "content": "q"}, msg])
        sent = stub2.payloads[0]["messages"][-1]
        self.assertNotIn("_reasoning", sent)
        self.assertNotIn("reasoning_content", sent)
        self.assertNotIn("_finish", sent)
        self.assertEqual(set(sent) <= {"role", "content", "tool_calls", "name",
                                       "tool_call_id", "refusal"}, True)

    def test_truncated_then_retry_with_bigger_budget(self):
        """max_tokens 被推理吃光、正文为空 → 自动加预算重试，而不是把空回答交上去。"""
        client, stub = make_client(
            [reply("", reasoning="很长很长的推理……", finish="length"),
             reply("这是正文", finish="stop")],
            max_tokens=200)
        msg = client.complete([{"role": "user", "content": "问"}])
        self.assertEqual(msg["content"], "这是正文")
        self.assertEqual(len(stub.payloads), 2)
        self.assertEqual(stub.payloads[0]["max_tokens"], 200)
        self.assertGreater(stub.payloads[1]["max_tokens"], 200)
        self.assertLessEqual(stub.payloads[1]["max_tokens"], 8192)

    def test_empty_answer_without_truncation_raises(self):
        client, _ = make_client([reply("", reasoning="只想了没答", finish="stop")])
        with self.assertRaises(LLMError):
            client.complete([{"role": "user", "content": "问"}])

    def test_tool_choice_required_falls_back_to_auto(self):
        bad = StubResponse(400, {"error": {"message":
               "Thinking mode does not support this tool_choice"}})
        client, stub = make_client([bad, reply("好的")])
        tools = [{"type": "function", "function": {"name": "f",
                                                   "parameters": {"type": "object"}}}]
        msg = client.complete([{"role": "user", "content": "q"}],
                              tools=tools, tool_choice="required")
        self.assertEqual(msg["content"], "好的")
        self.assertEqual(stub.payloads[1]["tool_choice"], "auto")


class TestPayloadAdaptation(unittest.TestCase):
    def test_tools_drop_response_format(self):
        client, stub = make_client([reply("ok")], json_mode=True)
        tools = [{"type": "function", "function": {"name": "f",
                                                   "parameters": {"type": "object"}}}]
        client.complete([{"role": "user", "content": "请输出 json"}], tools=tools)
        self.assertIn("tools", stub.payloads[0])
        self.assertNotIn("response_format", stub.payloads[0])

    def test_json_mode_needs_word_json_in_prompt(self):
        client, stub = make_client([reply('{"a":1}')], json_mode=True)
        client.complete([{"role": "user", "content": "你好"}])
        self.assertNotIn("response_format", stub.payloads[0])

        client2, stub2 = make_client([reply('{"a":1}')], json_mode=True)
        client2.complete([{"role": "user", "content": "以 json 输出"}])
        self.assertEqual(stub2.payloads[0]["response_format"], {"type": "json_object"})

    def test_tool_calls_normalized_to_json_string(self):
        client, _ = make_client([reply("", tool_calls=[
            {"id": "c1", "type": "function",
             "function": {"name": "lookup", "arguments": {"kw": "工资"}}}],
            finish="tool_calls")])
        msg = client.complete([{"role": "user", "content": "q"}])
        call = msg["tool_calls"][0]
        self.assertEqual(call["id"], "c1")
        self.assertIsInstance(call["function"]["arguments"], str)
        self.assertEqual(json.loads(call["function"]["arguments"]), {"kw": "工资"})

    def test_usage_captured(self):
        client, _ = make_client([reply("ok")])
        msg = client.complete([{"role": "user", "content": "q"}])
        self.assertEqual(msg["_usage"]["total_tokens"], 30)


class TestOfflineGuard(unittest.TestCase):
    """LCA_OFFLINE=1 时必须建不出真实客户端，防止测试里手滑打真 API。"""

    def test_real_client_blocked_in_offline_mode(self):
        cfg = ModelConfig(api_key="k", base_url="https://x/v1", model="deepseek-flash")
        with self.assertRaises(LLMError) as ctx:
            ChatClient(cfg)
        self.assertIn("离线", str(ctx.exception))

    def test_injected_stub_still_allowed(self):
        cfg = ModelConfig(api_key="k", base_url="https://x/v1", model="deepseek-flash")
        stub = StubHTTP([reply("ok")])
        msg = ChatClient(cfg, client=stub).complete([{"role": "user", "content": "q"}])
        self.assertEqual(msg["content"], "ok")


class TestJsonParsing(unittest.TestCase):
    def test_loose_parse_variants(self):
        self.assertEqual(parse_json_loose('```json\n{"a":1}\n```'), {"a": 1})
        self.assertEqual(parse_json_loose('说明：{"a":1} 完'), {"a": 1})
        self.assertEqual(parse_json_loose('{"a":1,}'), {"a": 1})
        with self.assertRaises(LLMError):
            parse_json_loose("完全没有 json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
