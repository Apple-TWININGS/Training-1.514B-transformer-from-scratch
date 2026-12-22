# V20 SFT 新增工具调用数据：ToolACE 审计、清洗、去重与抽样（2026-12-22）

> 范围：只做数据下载、审计、转换、清洗、去重、抽样与上传。**未训练、未 git commit、未改 checkpoint。**

## 1. 结论

| 项 | 结果 |
|---|---|
| 来源 | **Team-ACE/ToolACE** `data.json`（唯一来源；xLAM 不可用，见 §2） |
| 保留条数 | **4,800** 条，全部 `tag="tool_new"`，`{"prompt","answer","tag"}` 三键 |
| 工具调用类 | **4,200** 条，共 **10,031** 个调用：多工具（≥2 调用）**2,900** 条；单工具 **1,300** 条（其中零参调用 200 条） |
| 不调用文本类 | **600** 条：缺参追问 420 条（`clarify`）+ 工具不适用/无工具 180 条（`not_applicable`，其中 58 条 prompt 的工具列表是 `[]`） |
| 本地输出 | [`tool_new.jsonl`](../../.cache/sft_v20_extra/tool_new.jsonl)：4,800 行，13,942,517 bytes，SHA-256 `f7baea69b1be30b11d7f63f7df52d8099919883ab2b193d200187e3733343520` |
| 审计 JSON | [`tool_new_audit.json`](../../.cache/sft_v20_extra/tool_new_audit.json)（SHA-256 `bf5b5ba27fc9913ec6803632da587b64435005828b36529647b0860f0fc6def5`） |
| 抽样 20 条 | [`tool_new_sample20.jsonl`](../../.cache/sft_v20_extra/tool_new_sample20.jsonl)（5 multi + 5 single + 5 clarify + 5 not_applicable；SHA-256 `874d4120dc9cf7cc85d1b68e1d9eef42b60c1866a98326107a5fb675ce6dcf57`） |
| 构建脚本 | [`build_tool_new.py`](../../.cache/sft_v20_extra/build_tool_new.py)（seed=20261222，可复现） |
| 002 上传 | `/root/autodl-tmp/sft_v20_extra/tool_new.jsonl` — 已上传并核验 4,800 行、SHA-256 相同；`tool_new_audit.json`、`tool_new_sample20.jsonl` 同目录 |
| 未做 | 训练、git commit、checkpoint 修改 |

目标 2,000–5,000：取 **4,800**，其中多工具调用占调用类 69%（2,900/4,200），不调用占 12.5%（600/4,800）。

---

## 2. 数据来源与可用性

| 源 | 结果 | 证据 |
|---|---|---|
| `Team-ACE/ToolACE` / `data.json` | **使用** | 请求 `https://hf-mirror.com/datasets/Team-ACE/ToolACE/resolve/main/data.json` → 308 到 huggingface → 302 到 xet CDN；HEAD `X-Linked-Size: 37154735`；实际下载 37,154,735 bytes；下载文件 SHA-256 `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e`，与 `X-Linked-ETag` 一致；11,300 条记录；HF README: `license: apache-2.0`、`language: [en, zh]`、`synthetic` |
| `Salesforce/xlam-function-calling-60k` / `xlam_function_calling_60k.json` | **不可用，未使用** | hf-mirror HEAD → 302 到 huggingface → **401 Unauthorized**（gated）；`datasets-server.huggingface.co/rows?...` 返回 "The dataset does not exist, or is not accessible without authentication"；无 HF token，按任务约定使用可用的 ToolACE |

本地源文件：`.cache/sft_v20_extra/toolace_data.json`（37,154,735 bytes，SHA-256 同上）。

---

## 3. 源 schema 与转换

### 3.1 源 schema（实测）

- 顶层是 JSON list（11,300 条），每条键为 `["system", "conversations"]`。
- `system`：英文 system prompt + `Here is a list of functions in JSON format that you can invoke:\n` + **JSON 数组** 的工具定义 + 输出格式说明。工具定义形状：`{"name", "description", "parameters": {"type": "dict", "properties": {...}, "required": [...]}, "required": null}`（上游用 Python 风格类型名 `dict/int/float/string/boolean/array`，属性可有 `enum/default/items` 等）。
- `conversations`：`[{"from": "user"|"assistant"|"tool", "value": str}, ...]`；角色计数（全部 11,300 条）：assistant 13,819、user 12,452、tool 1,367；对话长度分布：2 条 10,500、6 条 262、8 条 232、10 条 207、12 条 93、4 条 6。
- **10,782** 条（95.4%）使用上述 JSON-schema system 格式：共 33,690 个工具定义、16,072 个唯一工具名，每条记录 0–9 个工具（均值 3.12）。其余 **518** 条 system 是 markdown / HTML 表格 / XML 标签 / 自定义调用格式（集中在 800–1317 等），**不转换、直接排除**。
- 10,782 条 JSON-schema 记录的**首条 assistant 消息**：方括号调用 `[...]` 9,179 条；带工具的文字 1,350 条；零工具文字 248 条；空 answer 5 条（9,179+1,350+248+5=10,782）。上游调用答案长这样：`[Market Trends API(trend_type="MARKET_INDEXES", country="us")]`、`[GetCompetitions()]`、`[SEC Filings(identifier="AAPL"), United States Away from Home Mobility API(string="2025-05-17")]`。工具名可含空格、逗号、括号、撇号（如 `Vehicle Identification Number (VIN) Lookup`、`Trip's Current Status`）；参数值含 str/int/float/bool/list/dict，内联 dict/list 常见，偶有 JSON 关键字 `true/false/null`。

### 3.2 转换规则

1. **只取每条记录的第一轮 user + 第一条 assistant 消息**作为 `prompt`/`answer` 的核心；后续轮次不使用。（注意：有 680/4,800 条最终样本的第一条 user 消息本身带有 ToolACE 上游拼接的 `Role definition: Inquirer/Response assistant ... Historical dialog data is as follows ...` 包装，这是上游把多轮续写压成一条 user 文本的产物；它自包含，保留，见 §8 局限。）
2. `system` → 解析出工具 JSON 数组 `tools`（`json.JSONDecoder.raw_decode`，成功 10,782/10,782；其中工具数 0 的记录 248 条）。
3. 方括号调用答案 → **schema-aware 解析器**：按当前记录的最长工具名在当前位置匹配、平衡括号找参数串、顶层逗号切分、`ast.literal_eval`（失败再 `json.loads`）解析参数值。避免被工具名内的逗号/括号和 `Trip's` 撇号误切。
4. 逐条校验（见 §4）；通过后转换为**每行一个 JSON 对象**的答案，多个调用换行分隔（与现有 `tool_step/tool_v4/tool_aligned` 多调用写法一致）：
   `{"tool": "函数名", "args": {...}}`
5. 不调用答案：保留原文（仅 strip），不加解释。最后每条写成 `{"prompt": ..., "answer": ..., "tag": "tool_new"}`。

**Prompt 模板**（调用类与不调用类共用同一个模板，便于模型学会“该调用/不该调用”的判断；前两行对齐现有 BFCL 评测的 `要求/问/答` 外壳）：

```text
要求：你是严谨的助手，严格按题目要求回答，不要解释。
问：请根据下面的工具定义选择是否调用工具；需要调用时只输出 JSON 工具调用，不要解释。
可用工具（JSON Schema）：
<compact JSON array of tool schemas>
输出格式：{"tool": "函数名", "args": {参数名: 参数值}}
需要同时调用多个工具时，每行输出一个 JSON 对象；不需要调用工具、没有可用工具或缺少必要参数时，直接用文字说明或向用户追问，不要编造调用。
问题：<首条 user 问题>
答：
```

### 3.3 校验结果（解析/语义合法性）

- 9,179 条调用候选中，18 条因含高风险滥用工具在解析前被排除；对余下 **9,161** 条逐条解析 + 校验，共 **17,281** 个调用、4,068 条多调用记录。
- 校验统计（全部为 0）：`parse_fail=0`、`unknown_tool=0`、`unknown_arg=0`、`missing_required=0`、`type_mismatch=0`、`enum_mismatch=0`、`nested_type_mismatch=0`、`duplicate_arg_key=0`、`strict_json_fail=0`、`records_with_repeated_identical_call=0`。
- 校验口径：工具名必须与同一记录 schema 的 `name` 完全一致；每个参数键在 `parameters.properties` 中；`parameters.required` 全给出；顶层类型按 schema 类型检查（`int/float/boolean/string/array/dict`，并支持 `["string","integer"]` 等联合类型；bool 不算 int）；数组 `items.type` 一层检查；`enum` 命中；JSON 严格 round-trip（无 NaN/Infinity）。
- 说明：上游答案的“参数是否真的来自用户话语”没有逐条语义核对；生成器补全默认值/占位值的情况存在（见 §8）。

### 3.4 样例（均取自上表 sample20 文件，完整 prompt/answer）

**样例 A — 单工具调用（sample20 #7；3 个候选工具，选中 1 个）**

```text
要求：你是严谨的助手，严格按题目要求回答，不要解释。
问：请根据下面的工具定义选择是否调用工具；需要调用时只输出 JSON 工具调用，不要解释。
可用工具（JSON Schema）：
[{"name":"Holiday 100 Songs API","description":"Provides information about the Greatest of All Time Holiday 100 Songs chart from Billboard.","parameters":{"type":"dict","properties":{"year":{"description":"The year for which the chart information is required","type":"int"},"artist":{"description":"The artist name for which the chart information is required (optional)","type":["string","null"]}},"required":["year"]},"required":null},{"name":"Get Playlist Details","description":"Retrieve details of a Spotify playlist, including playlist name, description, thumbnail, likes count, tracks count, and details of each individual song.","parameters":{"type":"dict","properties":{"url":{"description":"The URL of the Spotify playlist","type":"string"}},"required":["url"]},"required":null},{"name":"Greatest of All Time Artists","description":"Retrieve the list of greatest of all time artists in the music domain.","parameters":{"type":"dict","properties":{"range":{"description":"The range of artists to return (e.g., 1-10). If not specified, returns all results.","type":"string"}},"required":["range"]},"required":null}]
输出格式：{"tool": "函数名", "args": {参数名: 参数值}}
需要同时调用多个工具时，每行输出一个 JSON 对象；不需要调用工具、没有可用工具或缺少必要参数时，直接用文字说明或向用户追问，不要编造调用。
问题：Can you tell me which songs were on the top of the Billboard Holiday 100 chart in 2025?
答：
```
answer:
```json
{"tool": "Holiday 100 Songs API", "args": {"year": 2025}}
```

**样例 B — 多工具调用（sample20 #3；3 个候选工具，同一工具调用 2 次）**

```text
要求：你是严谨的助手，严格按题目要求回答，不要解释。
问：请根据下面的工具定义选择是否调用工具；需要调用时只输出 JSON 工具调用，不要解释。
可用工具（JSON Schema）：
[{"name":"German City Information API","description":"Provides information about a specific city in Germany. In case of ambiguity, it returns information for up to three cities. The returned values include population, average age, and nearby cities.","parameters":{"type":"dict","properties":{"city":{"description":"The name of the city for which you want to retrieve information","type":"string","default":"dresden"}},"required":["city"]},"required":null},{"name":"Check Search Status","description":"Get the status of your search using the request_id given in step 1.","parameters":{"type":"dict","properties":{"request_id":{"description":"Unique identifier for the search request","type":"string"}},"required":["request_id"]},"required":null},{"name":"Retrieve Random Bank by ID","description":"Retrieve a random bank record by its unique ID from the fake data generator.","parameters":{"type":"dict","properties":{"id":{"description":"The unique ID of the bank record to retrieve.","type":"int"}},"required":["id"]},"required":null}]
输出格式：{"tool": "函数名", "args": {参数名: 参数值}}
需要同时调用多个工具时，每行输出一个 JSON 对象；不需要调用工具、没有可用工具或缺少必要参数时，直接用文字说明或向用户追问，不要编造调用。
问题：Could you please check the status of my search requests with IDs '12345' and '67890'?
答：
```
answer:
```json
{"tool": "Check Search Status", "args": {"request_id": "12345"}}
{"tool": "Check Search Status", "args": {"request_id": "67890"}}
```

**样例 C — 不调用：缺少必填参数，追问（sample20 #12）**

```text
要求：你是严谨的助手，严格按题目要求回答，不要解释。
问：请根据下面的工具定义选择是否调用工具；需要调用时只输出 JSON 工具调用，不要解释。
可用工具（JSON Schema）：
[{"name":"PressureCalculator.computeFluidPressure","description":"Calculates the pressure exerted by a fluid at a given depth, considering the fluid's density and gravitational force.","parameters":{"type":"dict","properties":{"fluidDetails":{"description":"Details of the fluid including type, density, and depth.","type":"dict","properties":{"fluidType":{"description":"Type of the fluid (e.g., water, oil).","type":"string"},"density":{"description":"Density of the fluid in kg/m3.","type":"float"},"depth":{"description":"Depth at which pressure is to be calculated, in meters.","type":"float"}},"required":["fluidType","density","depth"]}},"required":["fluidDetails"]},"required":null}]
输出格式：{"tool": "函数名", "args": {参数名: 参数值}}
需要同时调用多个工具时，每行输出一个 JSON 对象；不需要调用工具、没有可用工具或缺少必要参数时，直接用文字说明或向用户追问，不要编造调用。
问题：Can you calculate the fluid pressure for water?
答：
```
answer:
```text
The given function "PressureCalculator.computeFluidPressure" can calculate the fluid pressure for water, but it lacks the required "density" and "depth" parameters. Please provide the density of the water in kg/m3 and the depth at which pressure is to be calculated in meters.
```

**样例 D — 不调用：工具列表为空，说明无法调用（sample20 #18）**

```text
要求：你是严谨的助手，严格按题目要求回答，不要解释。
问：请根据下面的工具定义选择是否调用工具；需要调用时只输出 JSON 工具调用，不要解释。
可用工具（JSON Schema）：
[]
输出格式：{"tool": "函数名", "args": {参数名: 参数值}}
需要同时调用多个工具时，每行输出一个 JSON 对象；不需要调用工具、没有可用工具或缺少必要参数时，直接用文字说明或向用户追问，不要编造调用。
问题：I need to find flights from San Francisco to Los Angeles. Can you help me with that?
答：
```
answer:
```text
There are no available functions provided to find flights. Therefore, I cannot directly help you with finding flights from San Francisco to Los Angeles using the given functions.
```

---

## 4. 审计、清洗与丢弃漏斗

过滤顺序：`高风险工具 → 凭据类参数键 → 占位密钥值 → 敏感内容 → 乱码 → BFCL 题面/函数名 → 内部去重`；因此下表各项互斥、可直接相减。

### 4.1 调用分支（首条 assistant 消息是 `[...]`）

| 步骤 | 丢弃条数 | 剩余 |
|---|---:|---:|
| 候选（10,782 JSON-schema 记录中） | — | 9,179 |
| 高风险滥用能力工具（生成假信用卡/支付卡、`sniffNetworkTraffic`、`exploitVulnerability`、`executeEthicalHack` 等命中工具名或描述） | 18 | 9,161 |
| 凭据类调用参数键（`password/api_key/apikey/token/secret/auth/authentication_token/access_token/jwt/license/key` 等精确键名） | 148 | 9,013 |
| 占位密钥参数值（`API_KEY`、`TOKEN`、`<JWT_TOKEN>`、`<MAP_ID>` 等字符串值；保留 `NA/na` 等正常枚举） | 5 | 9,008 |
| 敏感内容记录（见下表，多标签可重叠） | 264 | 8,744 |
| 乱码（控制字符/U+FFFD/疑似 mojibake） | 0 | 8,744 |
| BFCL 归一化问题精确命中 | 0 | 8,744 |
| BFCL 函数名（小写去符号归一化）命中 | 46 | 8,698 |
| 内部重复问题（小写、空白压缩、去尾部 `?.!` 后相同） | 54 | 8,644 |

- 敏感标签（记录数，可重叠）：`email 162`、`phone 67`、`credential 34`、`card 14`、`card_like 4`。
- **干净调用池 8,644 条**：多工具 3,799、单工具 4,845（其中零参 402）；总调用数 16,106。
- 最终保留 4,200 条；未抽中的 4,444 条为配额上限未选，不是质量淘汰。

### 4.2 不调用分支（首条 assistant 是文字，含零工具记录）

| 步骤 | 丢弃条数 | 剩余 |
|---|---:|---:|
| 非空文字候选：带工具文字 1,350 + 零工具文字 248 | — | 1,598 |
| 空 answer（另行先丢） | 5 | — |
| 高风险滥用能力工具记录 | 1 | 1,597 |
| 敏感内容记录（`email 16`、`credential 10`、`phone 7`、`card_like 1`） | 33 | 1,564 |
| 乱码 | 0 | 1,564 |
| 追问/要求用户提供密码、API key、OTP、卡号等的回答（`answers_requesting_credentials`） | 11 | 1,553 |
| BFCL 函数名归一化命中 | 9 | 1,544 |
| 内部重复问题 | 23 | 1,521 |
| 垃圾短文本（`"[No Need to Ask]"` 等） | 5 | 1,516 |
| 分类后排除：拒绝/其他 51 + 纯知识性回答 1 | 52 | 1,464 |

- 1,516 条分类：`clarify 789`、`not_applicable 675`、`refusal_other 51`、`informational_other 1`。
- **合规不调用池 1,464 条**（clarify + not_applicable）；最终抽 600 条，其余 864 条未抽中。
- 说明：`clarify` = 具备工具但回答在追问缺失参数（含 "lacks the required ..." 等句式也是陈述句，不强制带问号）；`not_applicable` = 无工具或说明所给工具均不适用；`refusal_other`（含“I cannot/ Unfortunately…”）不进入训练。

### 4.3 敏感/质量检查细则

- **邮箱**：正则匹配 `local@domain.tld` 即丢（即使合成/example.com）。
- **凭据值**：问题或答案中出现 `password(s)/passwd/api key/apikey/token/secret/session key/license key/private key/seed phrase/mnemonic ... is/are/=/:/'value'` 的形式即丢（含单双引号与弯引号；排除 "required/missing" 等非值词）；调用参数键命中凭据类键名即丢；答案为占位密钥值即丢。
- **支付卡**：卡号上下文中的 13–19 位数字，或不在上下文但通过 Luhn 的 13–19 位数字（含空格/连字符分组）即丢；ISBN、CNPJ、时间戳等不误伤（`NA` 等正常枚举不误伤）。
- **电话**：`phone/mobile/cell/tel/whatsapp/sms/contact number` 后 45 字符内出现 7–20 位的号码样式即丢（修复了只看“紧邻 is”漏掉 `phone numbers, one is ...` 的情况）。
- **敏感关键词扫描**（未作为自动丢弃依据、已人工看样例）：`api_key_like` 命中 0（无 `sk-…/AKIA…/ghp_…/-----BEGIN PRIVATE KEY-----` 等）；prompt injection 0；脏话 0；sexual 词只命中 NSFW 检测 API、性健康教育等良性 API 语境；violence 词只命中 "terrorist threat level" 这类 API 查询；未发现真实密钥。
- **最终文件独立复扫**：4,800 条中 email 0、凭据赋值 0、高风险工具 0、凭据类调用参数键 0（剩余 `license_plate`、`token_id`、`token_names`、`author` 等非凭据语义键名）、乱码 0；4,800 条 prompt 全部唯一；全部 answer 可按行 `json.loads` 且 key 仅为 `tool/args`；全部调用再次对 prompt 内 schema 校验，错误 0。

---

## 5. 抽样设计与保留配比

- 随机种子 **20261222**；`random.Random(seed).sample()` 在每个分层内按源行号抽样，最后用同 RNG shuffle；脚本运行两次产出一致（数据文件 SHA-256 相同）。
- 分层与配额（available → selected）：

| 层 | 可选 | 选中 | 层 | 可选 | 选中 |
|---|---:|---:|---|---:|---:|
| multi：2 calls | 1,554 | 1,150 | single+args：1 个工具 | 1,341 | 332 |
| multi：3 calls | 1,159 | 880 | single+args：2–3 个工具 | 1,351 | 334 |
| multi：4 calls | 851 | 650 | single+args：4–6 个工具 | 1,739 | 431 |
| multi：5+ calls | 235 | 220 | single+args：7+ 个工具 | 12 | 3 |
| single 零参：1–2 工具 | 49 | 24 | clarify | 789 | 420 |
| single 零参：3–4 工具 | 184 | 92 | not_applicable | 675 | 180 |
| single 零参：5–6 工具 | 167 | 83 | | | |
| single 零参：7+ 工具 | 2 | 1 | **合计** | | **4,800** |

- 最终构成：`call_multi` 2,900 + `call_single` 1,300 + `nocall_clarify` 420 + `nocall_not_applicable` 180 = **4,800**。
- 调用数/条：1 个 1,300；2 个 1,150；3 个 880；4 个 650；5 个 154；6 个 48；7 个 13；8 个 3；9 个 2。总计 **10,031** 个调用（多工具 2,900 条）。
- 每条可用工具数：0 个 58；1 个 1,159；2 个 873；3 个 705；4 个 550；5 个 591；6 个 549；7 个 169；8 个 132；9 个 14。最终出现的不同工具名 5,908 个。
- 长度（字符）：`prompt` min 269 / p10 854 / median 1,907 / mean 2,062 / p90 3,457 / p95 3,929 / p99 4,921 / max 8,887（>8000 字符 2 条，>12000 字符 0 条）；`question` median 189 / max 2,614；调用类 `answer` median 212 / max 2,852；不调用类 `answer` median 236 / max 1,773。
- 粗略 token（**仅按 chars/3.6 估算，未跑 tokenizer**）：prompt median ≈530、p95 ≈1,091、max ≈2,469；answer median ≈61、p95 ≈182、max ≈792。未做截断。

---

## 6. 去重与 BFCL overlap

- **内部去重**：问题规范化（小写、空白压缩、去尾部 `?.!`）后在调用与不调用两支全局去重：调用支丢 54 条，文字支丢 23 条；最终 4,800 条 prompt 全唯一。ToolACE 原始数据中 81 组重复问题（精确归一化）主要来自同题不同工具上下文或重采样。
- **BFCL 参照**：`.cache/external_mbpp_bfcl/data/BFCL_v3_simple.json`（既有评测同款 BFCL v3 `simple` 全量 400 条、370 个唯一函数名、400 个唯一题面；仅此一个类别可用）。
- **源级 overlap**：归一化题面精确匹配 **0**；函数名精确/大小写不敏感重叠 **12 个名字、15 条调用记录**（如 `calculate_triangle_area`、`convert_currency`、`send_email`、`time_zone_converter`）；再按“转小写后只留字母数字”归一化，重叠 **46 条调用记录 + 9 条文字支记录**，全部排除。
- **最终文件 overlap**：归一化题面精确 0；函数名精确/大小写不敏感 0；函数名 alnum 归一化 0。
- **近重复（不作硬去重，仅报告）**：最终 4,800 题 vs BFCL 400 题，token 集合 Jaccard 最大 **0.5882**（`simple_272` vs “Can you calculate the circumference of a circle with a radius of 5 and also for a radius of 10?”）；≥0.4 的 pair 15 个、≥0.5 的 4 个、≥0.6 的 **0** 个、≥0.8 的 0 个。残留的是同领域/同运算的模板相似题，不是原题复制。
- **与现有 V5 工具数据**：对照 `mix_v7_deleak.jsonl` 的 30,078 条去重 `tool_*` prompt，最终问题规范化文本作为子串命中 **0**（题面语言/模板不同，无复制重叠）。
- 未拿 BFCL v3 其它类别（multiple/parallel/multi_turn/irrelevance 等）做额外 overlap 检查，原因：本地仅有 `simple` 评测快照（见 §8）。

---

## 7. 抽样 20 条清单

完整 prompt/answer 在 [`tool_new_sample20.jsonl`](../../.cache/sft_v20_extra/tool_new_sample20.jsonl)（与输出同格式，可直接读）；按层各抽 5 条，固定顺序 multi → single → clarify → not_applicable。

| # | 层 | 问题（前 70 字符） | 工具数 | 调用数 |
|---:|---|---|---:|---:|
| 1 | multi | I have several attachments I need to download from my emails for a pro | 5 | 3 |
| 2 | multi | I'm evaluating the feasibility of a geothermal energy project in Reykj | 2 | 3 |
| 3 | multi | Could you please check the status of my search requests with IDs '1234 | 3 | 2 |
| 4 | multi | I am observing a study of laboratory animals, I need to get the blood  | 2 | 4 |
| 5 | multi | I'm writing an article on different sports events. Can you help me fin | 6 | 6 |
| 6 | single | Hi, I'm planning a road trip across Canada. Could you tell me the aver | 6 | 1 |
| 7 | single | Can you tell me which songs were on the top of the Billboard Holiday 1 | 3 | 1 |
| 8 | single | Could you please provide me with Chapter 3 of the Book of Genesis in t | 3 | 1 |
| 9 | single | Role definition: Inquirer: ... Historical dialog ...（多轮续写包装） | 3 | 1 |
| 10 | single | Role definition: Inquirer: ... Historical dialog ...（多轮续写包装） | 2 | 1 |
| 11 | clarify | I'm craving pizza. Can you help me find the nearest pizza place? | 1 | — |
| 12 | clarify | Can you calculate the fluid pressure for water? | 1 | — |
| 13 | clarify | I need to update the server configs for our game's main server. Could  | 2 | — |
| 14 | clarify | Can you check the current ranking for the NBA and also verify the rank | 1 | — |
| 15 | clarify | Can you calculate the gestational age for the neonate born on 2023-03- | 1 | — |
| 16 | not_applicable | I am trying to locate my old friends: John Doe from Florida, Jane Smit | 2 | — |
| 17 | not_applicable | Good evening! How's my old money-tree, Apple, doing today? Can you fet | 3 | — |
| 18 | not_applicable | I need to find flights from San Francisco to Los Angeles. Can you help | 0 | — |
| 19 | not_applicable | I have an app with the ID 'com.supercool.app'. I would like to analyze | 0 | — |
| 20 | not_applicable | Can you give me the career history of the motorsport team that has the | 0 | — |

> 抽样文件中 #18/#19/#20 的 answer 是“无可用函数”的说明；#20 的句式略泛（"None of the available functions can be used or the given question lacks the parameters required by the function."），属于零工具样本的原始合成回答，保留但见 §8 局限。

---

## 8. 局限与风险

1. **单一来源、单一数据家族**：xLAM 因 gating 401 未用；全部为 ToolACE 合成数据（HF 标注 `synthetic`，英文为主），没有真实用户工具调用日志，也没有第二来源做交叉验证。ToolACE README 声称上游有双层验证，但本次没有运行其验证器，也没有执行任何工具/API。
2. **System 格式覆盖不全**：只转换了 10,782 条 JSON-schema system 记录（10,740 条有非空工具列表）；518 条其它 system 格式（markdown/HTML/XML/自定义调用协议）整条放弃；未抽后续轮次（首条 assistant 是 tool 结果后的轮次）。
3. **首轮文本中夹带上游历史对话包装**：680/4,800 条 prompt 的“问题”包含 `Role definition: Inquirer/Response assistant ... Historical dialog ... Please continue your answer...` 模板（14.2%），是上游把多轮续写拼成单条 user 的格式，不是自然单轮提问；它们自包含、答案正确对应，但风格与其余 85.8% 不同。若 V20 想要完全干净的单轮风格，可在构建脚本中按 `Historical dialog data is as follows` 过滤（会少 680 条，仍 ≥4,000）。
4. **只验“schema 合法”，未验“语义最优/事实正确”**：未逐条判断函数是否选对、多调用是否必要、参数值是否被上游默认值/臆造补全；未做人工逐条审核（只看过随机样例）。例如 sample20 #20 的零工具说明较泛化（"None of the available functions can be used or the given question lacks the parameters required by the function."），不影响它是合法的不调用样本，但文风欠佳。ToolACE 生成器会在用户未给全参数时补默认值/占位符（已过滤凭据类占位；非凭据默认值保留）。
5. **正则式敏感过滤的边界**：保守丢弃了合成邮箱/电话/凭据/卡号样式的记录（共 264 调用 + 33 文字条），因此失去一部分本来合法的“发邮件/短信/支付/登录”示例；同时正则无法保证 100% 召回罕见格式的敏感值（如非标准分隔/编码）。仅检查了首轮 user/assistant 文本与工具名/描述的高风险词，未对 `system` 中工具 schema 的 `description/default/example` 做完整 PII 扫描；未使用外部 PII/毒性模型。
6. **不调用样本的口径是启发式**：1,464 条合规池来自 1,516 条分类结果；`clarify` 主要按“请求补充信息/缺失参数”词与问号规则分类（如 sample20 #19 的零工具说明被规则归入 not_applicable；个别纯知识型回答可能被 `REQUEST_RE` 的 "please/let me know" 误归入 clarify，占少数）。51 条拒绝/其他与 1 条纯知识回答被排除，没有人工逐条标注。
7. **不调用池没有做工具必要性的语义对抗验证**：`not_applicable` 的 675 条中，理论上存在“其实有工具能做但回答声称不能”的漏标；`clarify` 也未必是所有工具路径下最优回答。只能保证答案原文语法可读、不是空/乱码且未索要凭据。
8. **BFCL 只有 simple**：去重只与 BFCL v3 `simple` 400 条对齐；没有 multiple/parallel/multi_turn/irrelevance/live 等类别数据，因此只能报告 simple 的 0 overlap；近重复 Jaccard 最大 0.5882，模板相近题未强制删除。
9. **长度/预算**：prompt 最长 8,887 字符（粗估 2,469 token，仅 chars/3.6 估算，未跑 tokenizer）；2 条 >8,000 字符、0 条 >12,000。若 V20 训练有固定 max_len 截断，需要按实际 tokenizer 重新过滤或截断；本次未截断、未改 tokenizer。4,800 条中约 10,031 个调用，答案总字符约 1.2M（估算需以实际 tokenizer 为准）。
10. **上游质量问题不可消除**：原数据有 `required: null` 顶层字段、`parameters.type: "dict"` 等非标准 JSON Schema 写法（保留了原样）；有少部分工具名含特殊字符/空格（解析器已处理并校验通过），下游若做严格执行需注意；ToolACE 依赖合成 API 语义，不能保证这些 API 真实存在。

---

## 9. 复现与校验

```powershell
# 重新生成（确定性 seed 20261222；约 2 分钟）
python -X utf8 .cache/sft_v20_extra/build_tool_new.py

# 本地校验
(Get-FileHash .cache/sft_v20_extra/tool_new.jsonl -Algorithm SHA256).Hash
# f7baea69b1be30b11d7f63f7df52d8099919883ab2b193d200187e3733343520
(Get-Content .cache/sft_v20_extra/tool_new.jsonl).Count
# 4800
```

- 本报告所用数字全部来自 `build_tool_new.py` 写出的 [`tool_new_audit.json`](../../.cache/sft_v20_extra/tool_new_audit.json)（含漏斗、分层、长度、overlap、sample20 元数据）；另用独立 PowerShell/Python 复算过行数、SHA-256、每行 JSON 解析、prompt 唯一性、答案按行解析并对 schema 复验（错误 0）、最终敏感复扫（0）。
- 002 上传：`scp -P 20639 -i D:/from-laptop/.ssh/a800 ... root@connect.nma1.seetacloud.com:/root/autodl-tmp/sft_v20_extra/`；远端 `wc -l` = 4800、`sha256sum` = `f7baea...`、远端 Python 读回 = `remote_rows 4800 tags ['tool_new'] key_sets [('answer','prompt','tag')]`。同一目录同时有 `tool_new_audit.json`、`tool_new_sample20.jsonl`。
- 未提交 git（仓库其它 untracked/modified 文件与本任务无关，未动）；未启动训练、未改 checkpoint。
