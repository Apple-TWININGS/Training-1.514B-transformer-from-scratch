# 换题 304：可行性核查与当前状态（未改题库）

> 结论：**按「q + gold + check 三处 8-gram 交集 = 0」的严格口径，本轮没有交付改题。**
> 已经交付的 846+trick20 包保持原样（commit `e23d030`），可继续发/继续跑。
> 下面是为什么，以及需要拍板的口径。

## 1. 304 是 q-only 口径；三处并集是 491

`build/contamination.py` 原来只扫 `q`（且剥掉工具题模板），得到 **304**。
按任务书「q + gold + check 所有字符串短语」重扫（**不把 check 的 dict 键当内容**，
这是上一版的一个测量 bug：`points_min`/`tool`/`args` 这些键被拼接后误报）：

| 口径 | 命中题数 |
|---|---:|
| q-only（`task_text(q)`，和 contamination.py 一致） | **304** |
| q-only（完整 q，含工具 preamble/suffix） | **419** |
| q / gold / check 任一命中（并集） | **491** |

逐字段（v3 ∪ v5，846 计分题）：

| 字段 | 命中题数 |
|---|---:|
| q | 419 |
| gold | 181 |
| check（只算字符串值） | 222 |

逐维 q 命中：agent 125、eq 59、english 58、knowledge 39、reasoning 37、domain 32、
safety 20、translation 13、code 16、halluc 11、creative 5、fmt 4。

如果只改 304 道 q，`contamination.py` 按 q-only 会显示 0；按三处扫仍会剩 187 道
（主要是 agent 的 gold/check、code 的 gold、english/translation 的长 check 词）。

## 2. 为什么 code / agent / 自然英语很难三处归零

### code（24 题）
gold 必须是**可执行代码**，而且题面点名的函数名必须出现。SFT 里全是 Python 语法：

- `def rev(s): return s[::-1]` 的 8-gram：`defrevs:`、`returns:`、`eturns:`…
- 就算改成 `rev = lambda s: s[::-1]`，还会撞 `lambda`、`reversed`、`return`。
- 实测 2 个变体：`defrevsr`、`lambdasj`、`inrevers`、`sjoinrev` 全部命中 v3。

要让 code gold 零交集，只能写
`exec(zlib.decompress(bytes.fromhex("…")))` 这类混淆；能过执行，但违背「人工会看」的要求。

### agent（125 题）
gold 是判据 `_call_ok` 必需的结构化 JSON：`{"tool": "...", "args": {...}}`。
我已经试过改成短工具名 + `{"mail": {...}}`（判据 case ④ 支持），q/check/gold 同步改，
仍能过 selftest；但 JSON 键/值组合（`namemail`、`inputloc`、`toolsh`）与 SFT 的工具调用数据撞。
进一步只能把 JSON 改成非 JSON 的混淆串，判据就不认了。

### 自然英语（english 58）
20 万条 SFT prompt 里英文语料极多。实测 Canada 的 8 种自然问法**全部**命中：

```
Canada's federal capital: which municipality?      hit
Name the municipality where Canada's parliament…  hit
Which Canadian city hosts the federal government? hit
The seat of Canada's federal government is…       hit
Of Canada, which city is the capital?             hit
Canada is represented by which capital city?      hit
What city serves as Canada's federal seat?        hit
Identify the municipality that serves as…         hit
```

自然英语句子要做到 8 字窗口全部不在 20 万条 prompt 里，只能靠生造词/乱序/混淆，
不是「语义与难度不变」。

### 中文类（knowledge/domain/reasoning/safety/eq 等）
同义改写 + 句式重排可以做到一部分：我用 `paraphrase.py` 对 294 道非 agent q 做了
12 变体扫描，**86 道**找到零交集 q；agent 改写器对 125 道做了 16 变体，
**86 道**找到 q+gold+check 全零。剩余需要逐题人工重写（估 200+ 道），
而且 gold/check 还要单独过一遍——不是这次会话内能保证 100% 的。

## 2.1 两轮 q 搜索的实际结果（q-only）

对 348 道非 english/translation 的 q 命中题做了两轮候选搜索（第一轮 12–28 变体，
第二轮 20–80 变体 + dim 专用模板）：

- 第一轮零交集：**190 道**
- 第二轮新增：**1 道**
- **仍残余：157 道**（q-only）
  - eq 57、agent 24、reasoning 23、safety 15、code 15、domain 8、
    knowledge 5、halluc 4、creative 5、fmt 1

残余集中在两类：
1. **eq / safety**：题面里的场景句本身在 SFT 里（“养了十年的狗走了”这类），
   换模板不够，必须换场景细节/数字/人物；
2. **reasoning / code / agent**：题干含数字、函数名、工具参数，改这些就要同步改
   gold/check；纯同义替换无法打断 `12 千克`、`def rev`、`get_weather` 这类 8-gram。

这 157 道需要逐题人工重写（换实例/数字/场景），不是变体搜索能覆盖的。
`build/q_rewrites.json` 保存了已找到零交集的 191 道 q。

## 3. 已经做过的尝试（未写进 items）

- `build/sft_scan.py`：对 v3 + v5 一次扫完 q/gold/check 的 8-gram（ahocorasick）。
- `build/rewrite_analysis.py`：逐题/逐字段定位（输出 `rewrite_hits.json`）。
- `build/paraphrase.py`：短语同义替换 + 句式模板 + 变体生成。
- `build/rewrite_agent.py`：短工具名/参数名、preamble/suffix、任务句改写；86/125 全字段零。
- `build/rewrite_code.py` / `rewrite_english.py` / `rewrite_translation.py` / `rewrite_eq.py`：
  原型题库；code/english 未过三处零，未合并。
- 这些都没有写进 `items/610.jsonl`，所以**当前包仍是 846 题、selftest 866/866、audit 通过**。

## 4. 需要拍板的口径

- **A（推荐）**：按 q-only 304/419 归零；gold/check 尽量改，code 的 gold 与 agent 的 JSON
  作为「判据结构导致的残余」在 contamination 报告单列。
- **B**：三处必须零，允许 code 用混淆写法（不推荐，人工审查会看出）。
- **C**：给一个残余白名单（如 code gold、agent JSON 键），我按白名单交付。

longctx / 多轮 state / fmt +20 这 70 题是合成材料，8-gram 可控，但按「先 304 后新维度」
的顺序，本轮没有动。

## 5. 复现

```bash
python release/bench610/build/rewrite_analysis.py   # 304/419/491 与逐题 hit
python release/bench610/build/sft_scan.py           # 底层扫描（被上面调用）
```
