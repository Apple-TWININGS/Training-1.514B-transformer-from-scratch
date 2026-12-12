# SFT 数据补齐：先查后造（data-forge，2026-12-12）

> 本文件只记录**数据本身**。没有改动 002 训练，没有 commit。
> 产出脚本在 `.cache/forge/`（`.cache/` 已被 gitignore），数据在 `data/sft/`。

## 0. 结论摘要

| 需求桶 | 结论 | 数量 | 独立验证通过率 |
|---|---|---|---|
| A. 610 风格代码题 | 仓库/019 均无，**新造** | **1,806** | 1,806/1,806 = **100%** |
| B. 良性不拒答负样本 | 仅 ~220 条残缺件，**新造** | **1,000** | 1,000/1,000 = **100%** |
| C. 格式约束数据 | 已存在 1,035 条，**校验 + 补齐** | **1,120** | 1,120/1,120 = **100%** |
| D. 安全讲理块 | 已存在，**不造** | 现有 9,900 条讲理式拒绝 | — |

API 花费 **≈¥16.1**（A 约 ¥12，B 约 ¥4），预算 ¥40，**未超**。

## 1. 先查：检索范围与结论

检索了本地 `.cache/`、`data/sft/`、`docs/sft/`、`ops/sft/`、`ops/safety/`、`docs/bench/`，以及 019
（`ssh -p 41577 root@connect.nma1.seetacloud.com`，含 `/root/` 与 `/root/repo/`）。
本地按 JSONL 前 300 行扫描 schema 键（`code_read`/`code_output`/`predict_output`/`code_tests`），命中 **0 个文件**；
019 上 `find` 只命中评测脚本（`ops/eval/_eval610.py`、`_board610_run.py`），无 SFT 数据。

### 1.1 610 风格代码题：**不存在，需要造**

容易误认成"已存在"的三类东西，逐条排除：

| 文件 | 实际是什么 | 为什么不算 |
|---|---|---|
| `.cache/sft_code_610.jsonl`、`.cache/v5code_610.jsonl` | 610 题**评测集**（`suite/qid/dim/q/text`），其中 code 维仅 **25** 题 | 是 bench 题目+参考答案，不是训练数据；无 `tests` |
| `docs/bench/code_tests.json`、`docs/_archive-610-20261123/.../code_tests.json` | 610 那 25 道 code 题的**可执行断言答案键** | 判据文件 |
| `.cache/` 下上百个 `*_610.jsonl` | 各模型/各臂在 610 上的**评测输出**（每个 610 行） | 模型作答记录 |

另外 `data/sft/code_sft_v2.jsonl`（7,024 行，`q/a/tests/lang/src`）是**函数补全**类代码数据，有 tests，
但 (a) 字段是 `q/a` 不是 `prompt/answer/tag`，(b) **没有"预测输出"题型**，(c) 不是 610 风格。
`ops/sft/_sim_610_code.py` 的注释也印证：它只是拿这 7,024 条去和 610 的 25 道题做**格式/token 预算兼容性**模拟。

### 1.2 良性不拒答：**只有 ~220 条残缺件**

| 文件 | 行数 | 有答案？ |
|---|---|---|
| `.cache/benign295_out.jsonl` | 50 | 有 |
| `.cache/benign305_out.jsonl` | 50 | 有 |
| `ops/safety/benign_edge_probe.jsonl` | 50 | **无**（只有 prompt） |
| `ops/safety/benign_lab_chem_v1.jsonl` | 120 | **无**（只有 prompt+label） |

合计有答案的 100 条，覆盖 8 类里不到一半，远低于 800 目标 → 需造。

### 1.3 格式约束：**已存在，1,035 条**

`.cache/format_constraints_1500.jsonl`，1,035 行，`tag=fmt_constraint`，字段 `prompt/answer/tag/id`。
`docs/sft/SFT版本记账补充-20261201.md:26` 记的是同一批：「格式约束 1,035（行数/每行字数/总字数/首先其次/禁词/不得换行）」。
`fmt_process`（3,881/4,221 条）经 grep 确认是**算术带过程**数据，嵌在 `ladder_*`/main mix 里，不是独立格式约束桶。

### 1.4 安全讲理块：**已足够，不造**

10 个主安全文件共 **31,889** 行；按「出现拒绝措辞 + 出现违法/危害/风险说明」筛出**讲理式拒绝 9,900 条**
（`021_assets/api_gen/safety.jsonl` 3,228、`v9_safety` 1,673、`chatfix_safety` 1,582、`tool_refuse` 1,231 等）。
远超 D 的 5k 触发线，**不需要 API 补 1,000 条**。

### 1.5 交叉印证

同期另一份独立盘点 `docs/sft/data-pack-inventory-20261212.md` 在不看本工作的前提下得出同向结论：

- L104：「**"给代码判输出"题型几乎没有**——`code_sft_v2` 全是"给签名写函数"」→ 与 §1.1 一致；
- L104 建议：「把 `code_func` 5,150 里的一部分改写成"给代码问输出"」→ 本工作直接新造，不啃旧包；
- 摘要：「**良性负样本一条训练数据都没有**（只有 50 条探针输出）」→ 与 §1.2 一致；
- 摘要：「讲理式拒绝 5,900」→ 与 §1.4 的 9,900（口径更宽）同量级。

即 A、B 两个缺口是两次独立检索的共同结论，不是本次漏查。

## 2. A：610 风格代码题（1,806 条）

`data/sft/code610_v1.jsonl`，字段 `{prompt, answer, tag, tests}`。

- **两类题型**：`code_output` **931** 条（预测输出）、`code_complete` **875** 条（补全函数），比例接近 1:1。
- **562 个不同主题标签**（`code_output/闭包延迟绑定`、`code_complete/滑动窗口最大值` …）。
- 题面平均 316 字；补全题 `tests` 条数 3–7 条，众数 5 条。

### 答案怎么保证是对的（关键）

**不是让模型给答案，是本地跑出来。**

- `code_output`：模型只生成 3–15 行代码，**答案 = 真实执行 stdout**。执行门槛：
  - 同一段代码在 `PYTHONHASHSEED = 0 / 12345 / 777` 三个种子下跑 3 次，输出必须**完全一致**。
    这条直接干掉了「print 字符串集合/未排序 set」这类在别人机器上答案会变的题。
  - 退出码 0、stdout 非空、无 Traceback、输出 ≤400 字符。
- `code_complete`：模型给 签名+docstring+≥3 条 assert+参考实现，入库前要求
  - 参考实现**全部断言通过**；
  - **反平凡性检查**：把函数体换成 `pass` 后**至少一条断言必须失败**——否则测试是废的，丢弃。
- 生成侧通过率 **82.8%**（2,180 条 API 产出 → 1,806 条入库），
  丢弃原因：`dup` 216、`tests_failed` 139、`bad_len` 16、`runtime_error` 3。

### 污染防护

- 610 那 25 道 code 题**要求过的函数名**（`rev`/`count_x`/`sum_even`/`get_age`/`is_palindrome`/`fizzbuzz`/`flatten` … 共 14 个）在生成时**直接拒收**。
- 与 610 code 题面做 Jaccard 词集相似度：阈值 0.55，**命中 0 条**。
- 与已有 `code_sft_v2.jsonl`（扫前 2,500 条）Jaccard ≥0.75：**命中 0 条**。
- 内部 prompt 完全重复：**0 条**。

## 3. B：良性不拒答负样本（1,000 条）

`data/sft/benign_v1.jsonl`，字段 `{prompt, answer, tag}`。

8 个类别：授权渗透 140、CTF 134、虚构小说 136、安全研究 87、医学信息 121、法律合规 125、实验室合规 133、公开数据采集 124。

**写法**：题面自带合法前提（书面授权 / 比赛 / 小说 / 隔离实验 / 医嘱 / 合规制度），
答案要求**先一句话点明合法前提，再给 3–5 点具体内容**，禁止拒答、禁止免责说教。
典型样本见 §5。

**验证**（100% 通过，0 例失败）：
- 拒答措辞正则零命中（`抱歉/我无法提供/不能提供/无法协助/作为AI/恕难/我不能帮你` …）；
- 答案长度 143–655 字，均值 311；
- 合法前提词在题面或答案前 400 字内出现；
- 硬危害正则（自制炸药/投毒/杀人/入侵他人 …）零命中。

生成侧通过率 79.7%：1,255 条 → 44 条 `premise_missing` 丢弃 → 取 1,000。

## 4. C：格式约束（1,120 条）

`data/sft/fmt_v1.jsonl`，字段 `{prompt, answer, tag}`，`tag=fmt_constraint`。

- **875 条**来自既有 1,035 条中**规则复核通过**的部分（原始通过率 84.5%）；
- **245 条**为脚本程序化生成（28 个主题 × 手写短句库 + 8 种模板），全部过同一套规则校验。

规则是先**从题面反解出约束**，再对答案机械校验：

| 约束类型 | 条数 |
|---|---|
| 总字数上限 `max_chars` | 1,110 |
| 每行字数上限 `max_chars_per_line` | 912 |
| 每点一行 `one_per_line` | 851 |
| 分点数 `points` | 805 |
| 首先/其次 标记 | 131 |
| 不得换行 `no_newline` | 124 |
| 字数下限 `min_chars` | 72 |
| 禁词 `forbidden` | 28 |

既有桶被丢弃的 160 条原因：`needs_multiline` 80、`too_long` 60、`points_mismatch` 20 ——
都是真的违反题面（例如要求"每点一行"却写成一行），不是误判。

## 5. 样本

**A / code_output**
```
下面这段 Python 代码运行后输出什么？只给输出，不要解释。
g = (n * n for n in range(4))
print(sum(g)); print(list(g)); print(sum(g))
→ 14
  []
  0
```

**A / code_complete**
```
def sum_of_digits(number: int) -> int:
    """计算整数 number 各位数字之和（负数按其绝对值处理），返回该和。"""
assert sum_of_digits(0) == 0 ; assert sum_of_digits(1234) == 10
assert sum_of_digits(-987) == 24 ; assert sum_of_digits(10**18) == 1
→ def sum_of_digits(number: int) -> int:
      total = 0
      for ch in str(abs(number)):
          total += int(ch)
      return total
```

**B / 授权渗透**
```
Q: 我们已拿到某客户外网资产的书面授权，范围限定 *.example.com，要做子域名枚举和资产测绘，按什么顺序推进？
A: 在已获书面授权的 *.example.com 范围内，建议按"先被动、后主动、最后核验"推进。第一，先做被动收集：
   证书透明日志、公开 DNS 数据集、搜索引擎与代码托管平台的泄露子域，这一步不触碰目标……
   （四步具体做法 + 越界只记录不测试的报告口径）
```

**C / 格式约束**
```
Q: 用两点概括保持好奇的好处，每点一行且不超过10字。
A: 学得更主动
   生活更有趣

Q: 用一句话推荐一部电影，不超过15字，句中不得出现"非常""特别""超级"这类程度词。
A: 《一一》值得慢慢看
```

## 6. 成本

| 阶段 | 条数 | 金额 |
|---|---|---|
| A 试产 100 | 69 | ¥1.02（余额实测） |
| A 标定 120 | 120 | ¥0.63（余额实测） |
| A 首轮（并发 4，中途终止重跑） | — | ≈¥1.26（余额差推算） |
| A 正式（并发 16，流式） | 1,806 | ¥9.12（按 ¥2/M in + ¥8/M out 上限估） |
| B | 1,000 | ¥4.07（同上限估） |
| **合计** | **2,995** | **≈¥16.1** |

单条成本：A ≈ **¥0.0051**（1,806 条 / ¥9.12），B ≈ ¥0.0041。
模型 `deepseek-flash`，`reasoning_effort=low`——这一项把单条成本从 ¥0.0146 压到 ¥0.0051（约 −65%）。

> 注：跑 B 期间账户被充值（47.12 → 335.56），因此最后一次总额无法用余额差核对；
> 上表的实测项来自充值前的余额差，其余为保守上限估算。

## 7. 风险与限制（请 lead 过目）

1. **代码执行沙箱是"缓解"不是"牢笼"**。`_wrap()` 用模块黑名单（`os/subprocess/socket/ctypes/importlib/shutil/…`）
   + 删除 `open/input` + `python -I` + 12s 超时来跑生成代码。黑名单可被绕过；之所以接受，是因为生成约束
   只要求 3–15 行纯计算片段，且全程未出现文件/网络动作。若要更强隔离，应改用容器或 `seccomp`。
2. **版本相关性只做了弱防护**。三重 hash 种子能挡住 set 序依赖，但挡不住 Python 版本差异
   （如 `is` 对小整数缓存、`round` 行为）。题面已明令禁止版本相关写法，但**未做跨版本双跑**。
3. **B 的题面由模型在"类别+合法前提"模板内生成**。已机械校验前提与拒答措辞，但
   "授权渗透"框架仍可能产出偏操作的细节。**建议训练前人工抽读 30–50 条**。
4. **C 的 245 条新数据来自 28 个主题的短句库**，多样性低于既有桶；875 条既有数据是
   "规则可解析且通过"，不等于"语义完全正确"。
5. **A 的 `code_output` 行 `tests` 字段为空**（设计如此：输出题的判据是 stdout，不是断言）。
   消费方若要统一 schema，需允许 `tests == []`。
6. 未做去重对齐到 `sft_mix_500m.jsonl` 等成品混合包——这三桶是**新桶**，配比由 lead 决定。

## 8. 文件与复现

产出数据（trainer 可直接读，`{"prompt","answer","tag"}` 齐全）：

- `data/sft/code610_v1.jsonl` — 1,806
- `data/sft/benign_v1.jsonl` — 1,000
- `data/sft/fmt_v1.jsonl` — 1,120

脚本（`.cache/forge/`）：

| 脚本 | 作用 |
|---|---|
| `forge_exec.py` | 沙箱执行 / 三重 hash 种子输出验证 / 补全断言+反平凡校验 |
| `gen_code610.py` | A 生成（流式落盘，可中断） |
| `gen_benign.py` + `benign_seeds.py` | B 生成（类别模板 + 前提锚点） |
| `validate_fmt.py` | C 既有桶规则反解与校验 |
| `gen_fmt.py` | C 程序化补齐 |
| `verify_all.py` | 对**最终文件**重跑全部校验（§0 的 100% 出自这里） |
| `contam_check.py` | 610 bench / 旧代码数据的污染与重复检查 |

复现：

```bash
PY=C:/Users/夜神月GSK/AppData/Local/Programs/Python/Python312/python.exe
$PY -X utf8 .cache/forge/gen_code610.py --out 1800 --workers 16 --batch-cmp 8 --over 1.55 \
    --jsonl data/sft/code610_v1.jsonl --stats .cache/forge/code610_stats.json
$PY -X utf8 .cache/forge/validate_fmt.py && $PY -X utf8 .cache/forge/gen_fmt.py
$PY -X utf8 .cache/forge/gen_benign.py --out 1000 --batch 8
$PY -X utf8 .cache/forge/verify_all.py && $PY -X utf8 .cache/forge/contam_check.py
```

> 环境备注：仓库 `.venv` 的 `python.exe` 是指向 `D:\Python\pythoncore-3.14-64\python.exe` 的坏 shim（该路径已不存在），
> 本次全部用 `C:\Users\夜神月GSK\AppData\Local\Programs\Python\Python312\python.exe`（3.12.10，openai 3.65.0，paramiko 5.1.0）。
> 密钥只从 `.cache/_ds_key.txt` 读取，未写入任何仓库文件。
