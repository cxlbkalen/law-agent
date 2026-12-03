# 文书查（SinoVerdict）MCP：四个工具到底返回什么

> 本文基于 2026-11-17 的真实响应实测（公开测试 Key，案号 `（2021）京0108民初50899号`）。
> 字段名以服务端实际返回为准；服务方可能迭代，改动时以 `python -m mcpkit tools` 的描述为准。

**一句话结论：四个工具里只有 `get_judgment` 返回整篇判决书正文，其余三个都不给全文。**

| 工具 | 给什么 | 有正文吗 |
|---|---|---|
| `search_judgments` | 结果列表 + 命中片段 + 元信息 | ❌ 只有 `excerpt` 片段 |
| `get_judgment` | 判决书全文（可分段） | ✅ `matches[0].body` |
| `verify_case_number` | 案号是否收录 + 溯源三元组 | ❌ |
| `verify_quote` | 引文命中次数 + 上下文片段 | ❌ |

---

## 1. `get_judgment` —— 唯一的全文接口

```json
{
  "found": true,
  "caseNo": "（2021）京0108民初50899号",
  "body_chars": 3960,
  "body_available": true,
  "body_truncated": false,
  "ruling_in_body": true,
  "duplicate_records": 3,
  "struct": { "...": "结构化要素，服务端另给一份" },
  "body_range": {
    "offset": 0,
    "returned_chars": 800,
    "total_chars": 3960,
    "has_more": true,
    "next_offset": 800
  },
  "matches": [
    {
      "title": "张杨与小船出海教育科技（北京）有限公司一审民事判决书",
      "body": "北京市海淀区人民法院\n民 事 判 决 书\n（2021）京0108民初50899号\n原告：张杨，女，1982年6月5日出生…",
      "caseNo": "（2021）京0108民初50899号",
      "court": "北京市海淀区人民法院",
      "cause": "劳动争议",
      "province": "北京市",
      "date": "2023-03-08",
      "year": 2023,
      "caseType": "民事案件",
      "procedure": "一审"
    }
  ]
}
```

- `body` 是**清洗 HTML 后的判决书全文**：从法院名、文书种类、案号、当事人、诉讼代理人一路到尾部，不是摘要、不是片段。
- 不传 `max_chars` / `offset` → 一次返回整篇（几千字，长文书可达数万字）。
- 传了就按段返回，用 `body_range.next_offset` 续读。
- 同案号可能命中多条（`duplicate_records`，重复收录或不同版本），`matches[0]` 只是第一条。

### 分段读完整篇

```python
atom = MCPAtom.from_file("examples/wenshucha.json")

parts, offset = [], 0
while True:
    d = atom.call("get_judgment", {"caseNo": "（2021）京0108民初50899号",
                                   "offset": offset, "max_chars": 8000})
    m = (d.get("matches") or [{}])[0]
    parts.append(m.get("body") or "")
    rng = d.get("body_range") or {}
    if not rng.get("has_more"):
        break
    offset = rng.get("next_offset", offset + 8000)

full_text = "".join(parts)
```

> ⚠️ 每次分段调用都算 1 次调用额度，且**只要带正文就占全文额度**。公开 Key 每天 5 篇全文，
> 别拿它当爬虫用。

---

## 2. `search_judgments` —— 列表页，不是正文

```json
{
  "total": 4983,
  "total_is_exact": true,
  "match_mode": "terms",
  "match_mode_requested": "auto",
  "page": 1,
  "pageSize": 2,
  "results": [{
    "has_body": true,
    "body_chars": 3959,
    "body_truncated": false,
    "caseNo": "(2021)京0108民初50899号",
    "title": "张杨与小船出海教育科技（北京）有限公司一审民事判决书",
    "court": "北京市海淀区人民法院",
    "date": "2022-10-31",
    "year": 2022,
    "province": "北京市",
    "cause": "劳动争议",
    "plaintiff": "张杨",
    "defendant": "小船出海教育科技（北京）有限公司",
    "party_roles": [{"role": "原告", "name": "张杨"}, {"role": "被告", "name": "…"}],
    "referee_result": "一、张杨于本判决生效后十日内向…返还竞业限制补偿金60750元；…",
    "struct_parsed_from_fulltext": true,
    "score": 128.01765,
    "excerpt": "据此，要求确认其无需继续履行〖竞〗〖业〗〖限制〗义务…"
  }]
}
```

要点：
- `excerpt` 是**命中的那几句**，`〖〗` 标出命中词；不是开篇也不是全篇。
- `body_chars` 只是告诉你库内有多少字，**正文要另外拿**。
- `referee_result` 是「从全文按规则解析」的裁判结果，最多 400 字符，服务方明确说**非权威**。
- 想读全文：筛 `has_body=true` 的记录，拿 `caseNo` 调 `get_judgment`。
- `has_body=false` 表示库内只有元信息（老批次缺正文、调解结案不公开，或正文是二进制残片）。

---

## 3. `verify_case_number` —— 只给溯源凭证

```json
{
  "verdict": "exists",
  "caseNo": "（2021）京0108民初50899号",
  "title": "张杨与小船出海教育科技（北京）有限公司一审民事判决书",
  "court": "北京市海淀区人民法院",
  "date": "2023-03-08",
  "province": "北京市",
  "records_with_this_case_number": 3,
  "trace": {"note": "以「案号 + 法院 + 裁判日期」三元组作溯源凭证，可上中国裁判文书网自行核对。"}
}
```

- `verdict` 只有 `exists` / `not_found` 两种。**`not_found` 只代表本库查不到，不代表案号伪造**。
- 没有正文。用途是：模型或用户给出一个案号时，先核它是不是编的。

---

## 4. `verify_quote` —— 只给命中位置

```json
{
  "verdict": "verified",
  "occurrences": 2,
  "scoped_to_case": "（2021）京0108民初50899号",
  "found_in": [{
    "caseNo": "（2021）京0108民初50899号",
    "title": "张杨与小船出海教育科技（北京）有限公司一审民事判决书",
    "court": "北京市海淀区人民法院",
    "date": "2023-03-08",
    "context": "…张杨应向小船出海公司支付违反〖竞〗〖业〗〖限制〗义务〖违约金〗437400元…"
  }],
  "matching_note": "核验忽略标点与空白，受中文分词边界影响"
}
```

- 传 `caseNo` 可把范围锁到某一份判决，回答「这段话真是这个案子里说的吗」。
- 不传就是全库核。
- `occurrences` 是命中次数，`found_in` 只回前几条上下文。
- 核验忽略标点与空白，但受分词边界影响：**转述、增删实词会判未命中**，用完整句最稳。

---

## 5. 数据质量标记（务必按标记判断，别硬猜）

| 标记 | 含义 | 应对 |
|---|---|---|
| `body_truncated=true` | 该篇库内正文**已确认不完整**，结尾缺失 | 引用时说明截断；`referee_result` 仅在能确认是本院主文时给 |
| `body_unreadable=true` | 正文是无法解析的二进制残片 | `has_body=false`，只能按案号+法院查原文 |
| `body_markup=true` | 正文夹带 Word 原始标记 | 只取中文判决内容，忽略标记行 |
| `ruling_in_body=false` 且 `body_truncated=true` | 裁判主文不在库内正文里 | **不要推断判决结果** |
| `duplicate_records>1` | 同案号多条记录 | 需要时比对 `date` / `procedure` 取对应审级 |
| `has_body=false` | 库内只有元信息 | 常见于约 3.5% 的调解结案（法院原话一句） |

`_coverage` 里服务方自己声明：记录数**不是**案件数；检索是 **BM25 精确词汇**而非向量语义；
正文非空率约 91%（分层抽样估计）；`plaintiff/defendant/party_roles/referee_result`
是规则解析的**尽力结果，非权威**，风控/授信场景须以全文复核。

---

## 6. 计费与额度

```json
"_quota": {
  "plan": "public-test", "label": "公开测试",
  "used": 2371, "limit": 20000, "remaining": 17629,
  "body_used": 484, "body_limit": 1000, "body_remaining": 516,
  "ip_used_today": 19, "ip_daily": 20,
  "ip_body_used_today": 4, "ip_body_daily": 5
}
```

- **两套额度**：调用次数（`ip_used_today`/`ip_daily`）与**全文篇数**（`ip_body_used_today`/`ip_body_daily`）。
- 公开测试 Key：每 IP 每天 20 次调用，其中全文最多 5 篇。
- 正式 Key（`WSC_API_KEY`）：按账号计，免费额度更高。
- **参数错误、未知工具不计费**；只有成功返回才扣。
- 最贵的操作是 `get_judgment` 带正文，检索类工具便宜。

---

## 7. 推荐调用链

```
用户问题
  └─ search_judgments（pageSize 2–3，法律术语，别用口语）
       └─ 挑 has_body=true 的记录
            └─ get_judgment（需要引文就 offset 分段，别一次拉几万字）
                 └─ 引用案号前：verify_case_number
                      └─ 引用判词前：verify_quote（完整句）
```

`verify_*` 是**反幻觉闸门**：模型写出来的案号和判词，落笔前先过一遍，
避免把「库内没有」写成「大概有」。

---

## 8. 在 mcpkit 里的对接注意

1. **默认截断**：`call_text()` 默认按 `max_result_chars`（默认 8000）截断，比一篇完整判决短。
   要整篇用 `atom.call(...)` 或 `call_text(..., max_chars=60000)`。
2. **自动剔除元数据**：`call_text()` / 适配层默认丢掉 `_coverage`（每次上千字符的固定说明），
   要保留传 `drop_keys=None`。
3. **工具名与参数**：`pageSize`（不是 `page_size`）、`caseNo`（不是 `case_no`）、
   `match_mode` 取 `auto|terms|phrase`。全角半角括号服务端都能吃。
4. **错误形态**：工具报错会抛 `MCPToolError`（`code="tool_error"`），
   在 Agent 里默认转成 `{"error": ...}` 文本返回给模型，不炸图。
