# SFT V20 带函数签名代码数据：`funcsig_code`（2026-12-22）

针对 V20 SFT 计划中的「带函数签名的代码 SFT（MBPP prompt-only 失败主因是函数名猜错）」新增的数据。**本次未训练、未 git commit、未改 checkpoint。**

## 结论速览

| 项目 | 结果 |
|---|---|
| 最终保留 | **500 条**（目标 350–500，按 500 上限截断） |
| 原始生成候选 | 793 条（132 次 DeepSeek API 调用，0 次失败；2 波生成） |
| 生成 → 测试全过 | **539 / 793 = 67.97%**（静态检查通过后 539 / 775 = 69.55%） |
| 最终保留集独立复跑 | **500 / 500 = 100%**（每条 3–5 个 `assert` 全过；独立脚本、独立子进程） |
| prompt 明确含函数名 + 参数签名 | **100%**（498 条为 `def name(...):` 形式；2 条为 `Signature:\nname(...):` 形式）；逐条用 AST 核对 answer 的参数名/顺序/默认值一致 |
| 唯一函数名 / 唯一题面 | **500 / 500**（函数名、归一化 prompt 均无重复；近重复 0） |
| 本地输出 | `.cache/sft_v20_extra/funcsig_code.jsonl`（713,572 bytes，sha256 `f425192c4135636f1b9123910511557ba18769f5dfc9bedd9e36029882aecea4`） |
| 002 上传 | `/root/autodl-tmp/sft_v20_extra/funcsig_code.jsonl`（500 行，sha256 与本地一致；审计 json 同步上传） |

## 数据格式

每行一个 JSON 对象，仅 4 个字段：`{"prompt": ..., "answer": ..., "tests": [...], "tag": "funcsig_code"}`。

- `prompt`：英文题面。以 `Signature:` 开头，给出显式函数签名（函数名 + 参数列表，可带类型注解）；随后给输入类型/形状、返回值及精确语义、约束、2–5 个输入→输出示例；不含答案代码。
- `answer`：完整可运行 Python 代码，函数名/参数名/顺序/默认值与 prompt 签名一致；只使用白名单标准库模块（math/re/string/collections/itertools/functools/heapq/bisect/typing/decimal/fractions/operator/statistics/json/unicodedata/copy/`__future__`）。
- `tests`：3–5 条独立可运行 `assert` 语句（每行一条），调用该函数，含正常用例与边界用例。
- `tag`：固定 `funcsig_code`。
- 审计用 `raw_id`、wave、topic、签名解析结果、执行结果等放在独立的 `funcsig_code_kept_meta.jsonl` / `funcsig_code_kept_full.jsonl` 中，不混入交付 JSONL。

## 生成

- 参考 `.cache/_gen_bench_v14.py` 的并发 `urllib` 调用方式，脚本 `.cache/sft_v20_extra/funcsig_code_gen.py`。
- API：本机 `.cache/_ds_key.txt` 的 DeepSeek key；请求 `model=deepseek-chat`（响应 model 显示 `deepseek-flash`），`response_format=json_object`，16 线程并发。
- 两波：w1 84 次 × 6 题 → 505 条（temperature 1.0，seed 20261222，topic offset 0）；w2 48 次 × 6 题 → 288 条（temperature 0.8，seed 20261223，topic offset 9，并在生成提示中增加了「返回前逐一自检 prompt 示例与 tests 必须与 answer 一致」）。两波均全部调用成功，w1 69.9 s、w2 39.2 s。
- Token 用量：prompt 96,908 + completion 371,121 = 468,029。
- 32 个主题轮转（字符串/列表/字典/数论/矩阵/区间/栈队列/排序/滑窗/位运算/统计/模拟/日期/嵌套数据/图/组合/解析/归一化/集合/堆/括号/几何/棋盘/校验格式化/整数金额/前后缀/循环置换/词频统计/编码解码/趋势单调/批量归并/一维路径），每个 batch 另有随机风格提示（边界规则、tie-break、不可变输入等），以增加多样性。
- 生成阶段产物：`funcsig_code_raw_w1.jsonl`（505）、`funcsig_code_raw_w2.jsonl`（288）、各自的 `.stats.json` 与日志。

## 审核流程与漏斗

脚本：`.cache/sft_v20_extra/funcsig_code_validate.py`（结构检查 + 子进程执行 + 变异检查 + 去重 + benchmark 守卫 + 500 上限截断）；另有完全独立的 `.cache/sft_v20_extra/funcsig_code_final_check.py` 对最终文件复跑。

| 阶段 | 剩余 | 淘汰 | 主要淘汰原因 |
|---|---:|---:|---|
| 原始候选 | 793 | — | w1 505 + w2 288 |
| 静态检查 | 775 | 18 | `test_count` 不在 3–5（13）、签名与 prompt 不一致（3）、answer 语法错误（1）、test 含禁用 token（1） |
| answer+tests 子进程执行 + 变异检查 | 539 | 236 | tests 至少 1 条 assert 失败（228）、tests 无判别力（缺函数仍通过/None stub 全过，7）、执行超时 10 s（1） |
| 去重 + benchmark 守卫 + 人工复核剔除 | 532 | 7 | 同名函数（4）、人工复核剔除（3，见下） |
| 截断至上限 500 | **500** | 32 | 随机截断（review 过的 30 条受保护必留） |

### 测试执行与变异检查（逐条）

- 每条在独立临时目录、`python -I -X utf8` 子进程、`stdin=DEVNULL`、最小环境变量、10 s timeout 下执行；answer 以 `exec` 载入后逐条运行 tests。
- 为排除测试顺序依赖：每条 assert 还会在**全新命名空间**中重新载入 answer 后单独运行（fresh-ns 检查）。
- 缺函数变异：把主函数从命名空间移除后，每条 assert 都必须失败（否则判为弱测试）。
- None-stub 变异：把主函数替换为恒返回 `None` 的 lambda 后，至少一条 assert 必须失败（否则判为弱测试）。
- 结果：raw 793 → 539 全过；最终保留 500 条再经独立复跑脚本（不 import validator、重新在全新子进程执行）**500/500 通过**，无超时、无失败。最终测试条数分布：5 条 475 个、4 条 24 个、3 条 1 个。
- 注意：这里的「测试通过率」衡量的是生成数据的**内部自洽性**（answer 能通过同一批模型生成的 tests），不等价于外部正确性证明；见「局限」。

### 签名检查（逐条 AST）

- 从 answer 的 AST 取顶层函数及参数结构（位置参数/仅位置参数/`*args`/keyword-only/`**kwargs`、参数名顺序、默认值文本），从 prompt 提取 `def name(...):` 头（或 `name(...)` 行内形式）解析后比较，要求 name、参数名与顺序、kind、默认值全部一致；类型注解不要求一致。
- raw：answer 可解析的 792 条中，`def` 形式参数匹配 781 条（98.61%），含行内显式签名的任一形式 789 条（99.62%）。
- 最终 500 条：`def` 形式 **498 条（99.6%）**，行内显式签名 **2 条**（`second_smallest_with_ties(values):`、`kth_with_duplicates(numbers, k):`，均在 `Signature:` 下给出函数名与完整参数列表），显式签名合计 **100%**。
- 其它题面信号：含示例提示（`Examples` / `->` / `e.g.` 等）100%；含 `return` 语义描述的 96.8%；函数名在 prompt 中出现 ≥3 次的比例 63.6%（部分题面示例只写「输入 -> 输出」而不重复函数名，用于让模型同时学会从签名取函数名）。

### 去重与防照抄

- 最终集合函数名 500 个全唯一，归一化 prompt（小写 + 去标点 + 压空白）500 个全唯一；5-gram Jaccard ≥ 0.78 的近重复检查 0 命中。
- 执行通过后仍发现 4 条与已保留项同名函数（保留先出现者），已删。
- Benchmark 守卫使用本仓库现成的 HumanEval（164 条，`HumanEval.jsonl` 的 `entry_point`/`prompt`/`test`）和 sanitized MBPP（427 条，`sanitized-mbpp.json` 的 `code`/`prompt`/`test_list`）：
  - 函数名（小写）完全相同的候选 → 丢弃；
  - tests 归一化后与 benchmark 的 assert 行完全相同的候选 → 丢弃；
  - benchmark 题面 4-gram 有 ≥50% 被包含在生成 prompt 中 → 丢弃。
  - 本轮执行通过的 539 条中没有命中以上任何一条（0 条因 benchmark 守卫被删）；去重删除的 7 条 = 4 条同名 + 3 条人工剔除。因此最终数据未直接照抄 MBPP/HumanEval 的函数名、题面或 assert 原文（但这不是全量去泄漏证明，见局限）。

## 长度分布（最终 500 条，字符数/行数）

| 维度 | min | p25 | median | p75 | p90 | p95 | max | mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prompt 字符 | 270 | 518.5 | 643.0 | 770.3 | 904.0 | 1043.1 | 1849 | 666.5 |
| answer 字符 | 61 | 207.8 | 309.5 | 462.5 | 639.3 | 786.6 | 1516 | 360.7 |
| answer 行数 | 2 | 7 | 10.5 | 15 | 21.1 | 25.1 | 51 | 11.7 |
| tests 总字符 | 152 | 244.8 | 274.0 | 315.0 | 354.0 | 395.2 | 581 | 283.9 |

- 测试条数：5 条 × 475、4 条 × 24、3 条 × 1。
- 带辅助顶层函数的条目：3 / 500。
- 主题分布：32 个主题均有保留，单主题 6–27 条（最多 `set operations, deduplication and overlap logic` 27；最少 `cyclic and permutation operations on lists` 6），完整分布见 `funcsig_code_audit.json` 的 `topic_distribution`。
- 边界测试启发式（只做 assert 文本正则统计，不是语义证明）：97.8% 的条目至少含「空字面量 / 0 / 负数 / 单元素或短列表」之一；其中空字面量 75.8%、0 为 64.0%、负数 33.2%、单元素/短列表 47.0%。

## 人工抽样复核（≥20 条）

- 抽样：按主题分层、确定性 hash 抽样，覆盖 32 个主题取 30 条（`funcsig_code_review_sample.jsonl`，可读 dump 为 `funcsig_code_review_part1..3.md`）；逐条阅读 prompt / answer / tests，并核对题面示例输出、边界语义、命名与签名一致性。另补抽 3 条（`funcsig_code_review_extra.jsonl`）作为被剔除项的替补并复核通过。详细记录见 `.cache/sft_v20_extra/funcsig_code_review_notes.md`。
- 说明：本复核由本会话的 AI agent 逐条阅读完成，不是独立外部人类标注员。
- 复核 33 条中 **30 条通过，3 条不达标并剔除**；通过 30 条全部在最终保留集中（截断时受保护）。剔除项：

| raw_id | 函数名 | 剔除原因 |
|---|---|---|
| 83 | `nested_max_tree_metric` | answer 含一整段未被调用且分支不可达的死代码；函数名说 max 但需求取 min。 |
| 162 | `odd_even_block_permutation_count` | prompt 开头是自纠式元话语（「...equal length? Clarified below. Actually, return the parity...」），且名字说 count 实际返回 parity。 |
| 245 | `min_rotation_prefix_balance` | **tests 漏检的语义不一致**：prompt 的 circular 定义要求计入首尾相邻 jump（此计数对旋转不变，最小 k 恒为 0），answer 却只统计线性相邻，对 `[1,2,-3,4]` 返回 2 而按 prompt 应为 0；现有 5 条 tests 恰好都返回 0。 |

- 通过项中记录的轻微瑕疵（不影响语义/可执行性，保留）：raw 233 `unwind_descending_stack` 的「repetitions pop from the top」表述略怪；raw 637 `count_steps_with_parity_tiebreak` 名字提 tiebreak 而题面说无需 tie-break；raw 787 `split_cents_by_basis_points` 题面提到 `leftover<0` 的分支，但 floor 除法下该分支实际不可达（冗余）。

## 样例（均取自最终 JSONL）

### 样例 1：`rotate_ascii_letters`（raw_id 364，抽样 r01）

Prompt：
```
Signature:
def rotate_ascii_letters(text: str, shift: int) -> str:

Apply a Caesar shift to the ASCII letters in text. Uppercase letters 'A'-'Z' and lowercase letters 'a'-'z' each stay within their own alphabet, wrapping around modulo 26. Any other character (digits, spaces, punctuation, non-ASCII) is left unchanged. A negative shift moves letters backward; any integer shift (positive, zero, or negative) is allowed. The input text is any string.

Examples:
rotate_ascii_letters("Abz", 2) -> "Cdb"
rotate_ascii_letters("Hello, World!", 0) -> "Hello, World!"
rotate_ascii_letters("abcXYZ", -1) -> "zabWXY"
```
Answer：
```python
def rotate_ascii_letters(text: str, shift: int) -> str:
    out = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append(chr((ord(ch) - 65 + shift) % 26 + 65))
        elif "a" <= ch <= "z":
            out.append(chr((ord(ch) - 97 + shift) % 26 + 97))
        else:
            out.append(ch)
    return "".join(out)
```
Tests：
```python
assert rotate_ascii_letters("Abz", 2) == "Cdb"
assert rotate_ascii_letters("Hello, World!", 0) == "Hello, World!"
assert rotate_ascii_letters("abcXYZ", -1) == "zabWXY"
assert rotate_ascii_letters("", 5) == ""
assert rotate_ascii_letters("123", 7) == "123"
```

### 样例 2：`merge_sorted_streams`（raw_id 503，抽样 r21）

Prompt：
```
Signature:
def merge_sorted_streams(streams: list[list[int]], limit: int):

`streams` is a list of 0 to 200 sorted lists of integers (each list has 0 to 5000 elements, values in [-10**9, 10**9], each individually sorted ascending). Merge all lists and return the first `limit` values of the combined sorted order (ascending), where `limit` is an integer >= 0. If fewer than `limit` values exist in total, return all of them. Duplicates are preserved. Return [] if `limit` is 0 or all streams are empty.

Examples:
[[1, 4], [2, 3]], limit=3 -> [1, 2, 3]
[[5], [], [1, 9]], limit=5 -> [1, 5, 9]
[], limit=4 -> []
```
Answer：
```python
def merge_sorted_streams(streams: list[list[int]], limit: int):
    if limit <= 0 or not streams:
        return []
    import heapq
    heap = []
    for index, stream in enumerate(streams):
        if stream:
            heap.append((stream[0], index, 0))
    heapq.heapify(heap)
    merged = []
    while heap and len(merged) < limit:
        value, stream_index, position = heapq.heappop(heap)
        merged.append(value)
        next_pos = position + 1
        stream = streams[stream_index]
        if next_pos < len(stream):
            heapq.heappush(heap, (stream[next_pos], stream_index, next_pos))
    return merged
```
Tests：
```python
assert merge_sorted_streams([[1, 4], [2, 3]], 3) == [1, 2, 3]
assert merge_sorted_streams([[5], [], [1, 9]], 5) == [1, 5, 9]
assert merge_sorted_streams([], 4) == []
assert merge_sorted_streams([[1, 1], [1]], 2) == [1, 1]
assert merge_sorted_streams([[7, 8]], 0) == []
```

## 文件清单

| 路径 | 说明 |
|---|---|
| `.cache/sft_v20_extra/funcsig_code.jsonl` | **最终交付**，500 行，仅 prompt/answer/tests/tag |
| `.cache/sft_v20_extra/funcsig_code_audit.json` | 审计：漏斗计数、淘汰原因、签名率、长度分布、主题分布、benchmark 守卫、人工剔除清单 |
| `.cache/sft_v20_extra/funcsig_code_final_check.json` | 独立复跑最终 500 条的结果（500/500、唯一性、签名字段） |
| `.cache/sft_v20_extra/funcsig_code_kept_meta.jsonl` | 每条保留项的 raw_id / name / 签名解析 / topic / 长度 / 边界标记 |
| `.cache/sft_v20_extra/funcsig_code_kept_full.jsonl` | 保留项完整记录（含 `_meta`、执行结果） |
| `.cache/sft_v20_extra/funcsig_code_rejected.jsonl` | 所有被拒/被去掉项及原因 |
| `.cache/sft_v20_extra/funcsig_code_raw_w1.jsonl`、`funcsig_code_raw_w2.jsonl` | 两波原始生成 505 + 288 条 |
| `.cache/sft_v20_extra/funcsig_code_gen.py` | 生成脚本 |
| `.cache/sft_v20_extra/funcsig_code_validate.py` | 校验/去重/截断脚本 |
| `.cache/sft_v20_extra/funcsig_code_final_check.py` | 独立最终复跑脚本 |
| `.cache/sft_v20_extra/funcsig_code_sample.py` | 分层抽样脚本 |
| `.cache/sft_v20_extra/funcsig_code_review_sample.jsonl`、`funcsig_code_review_part1..3.md`、`funcsig_code_review_extra.jsonl`、`funcsig_code_review_notes.md` | 人工复核样本、dump 与逐条记录 |
| `.cache/sft_v20_extra/funcsig_code_manual_drop.txt`、`funcsig_code_reviewed_keep.txt` | 人工剔除名单与复核通过保护名单 |
| `docs/sft/sft-v20-funcsig-code-20261222.md` | 本报告 |

002 上传（验证：`wc -l` = 500，`sha256sum` = `f425192c4135636f1b9123910511557ba18769f5dfc9bedd9e36029882aecea4`，大小 713,572 bytes，与本地一致）：

- `/root/autodl-tmp/sft_v20_extra/funcsig_code.jsonl`
- `/root/autodl-tmp/sft_v20_extra/funcsig_code_audit.json`（附带上传）

## 复现命令

```powershell
$env:PYTHONIOENCODING='utf-8'
python -X utf8 .cache/sft_v20_extra/funcsig_code_gen.py --wave w1 --calls 84 --per 6 --workers 16 --seed 20261222 --topic-offset 0 --out .cache/sft_v20_extra/funcsig_code_raw_w1.jsonl --log .cache/sft_v20_extra/funcsig_code_gen_w1.log
python -X utf8 .cache/sft_v20_extra/funcsig_code_gen.py --wave w2 --calls 48 --per 6 --workers 16 --seed 20261223 --temperature 0.8 --topic-offset 9 --out .cache/sft_v20_extra/funcsig_code_raw_w2.jsonl --log .cache/sft_v20_extra/funcsig_code_gen_w2.log
python -X utf8 .cache/sft_v20_extra/funcsig_code_validate.py --raw .cache/sft_v20_extra/funcsig_code_raw_w1.jsonl .cache/sft_v20_extra/funcsig_code_raw_w2.jsonl --workers 8 --timeout 10 --max-keep 500
python -X utf8 .cache/sft_v20_extra/funcsig_code_final_check.py
```

## 局限

1. **LLM 合成数据**：prompt/answer/tests 均由 DeepSeek API 生成；tests 与 answer 同源，可能共享同一个语义误读而一起「全过」。人工抽样 33 条中发现 1 条这样的语义不一致（raw_id 245，已剔除）和 2 条代码/命名质量不合格（raw_id 83、162，已剔除）；未抽样的约 470 条仍可能存在个别同类问题。测试通过率 100% 只保证内部自洽，不是独立正确性证明。
2. **题面示例未做机器校验**：生成提示要求自检示例/tests/answer 一致，自动流程只执行 tests，未逐条对 prompt 中示例做程序化核对；人工抽样核对了示例但非全量。
3. **难度偏易到中等**：多为 10–20 行左右的单函数微题（answer 中位 10.5 行），只覆盖纯函数、确定性、白名单标准库，没有类/IO/异步/第三方库/大型算法题；对 MBPP 函数名与签名遵循的训练目标合适，但不等同于通用代码能力全覆盖。
4. **部分命名略怪**：函数名由模型生成，个别名字与语义有轻微不贴切（如 `count_steps_with_parity_tiebreak` 实际无 tie-break），但 prompt 明确给出签名且题面/代码/tests 自洽，故保留。数据面向「按给定签名写函数」，不建议把函数名当作自然语义标签单独使用。
5. **防照抄范围有限**：仅用本机 HumanEval（164）与 sanitized MBPP（427）做了函数名/测试行/题面 4-gram 守卫（0 命中），未对 V5/V11/V20 全量 SFT 语料或互联网做全量去泄漏/相似度扫描；也未做 CMMLU 等其它 benchmark 的交叉检查（本题为英文代码题，相关性低）。
6. **截断**：执行+去重后共 532 条合格，按 500 上限随机截掉 32 条（其中人工复核过的 30 条受保护）；被截掉的 32 条本身也是通过校验的候选，未另行评估。
7. **「人工复核」的定义**：由本会话 AI agent（而非外部人类标注员或第二名独立标注员）逐条阅读 33 条，存在复核者与生成模型同源带来的盲区。
8. **未训练**：按要求没有启动训练、没有 git commit、没有改动任何 checkpoint。
