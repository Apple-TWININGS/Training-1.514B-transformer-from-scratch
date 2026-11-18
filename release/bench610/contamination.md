# 污染报告（contamination）

> 所有数字由 `build/contamination.py` 重算；定义写死在脚本顶部。
> 结论：**题间同维重复 0；与 SFT 有少量 8-gram 交集（见 §2）；
> 与公开语料的污染无法排除（§3）。**

## 1. 题间自重叠（items 两两）

定义：题面去空白/标点后取 8-gram，`|A∩B| / min(|A|,|B|)`；
先剥掉工具题模板（`可用工具：…`、`只输出一个 JSON…`）。

- 题数：**846**
- 有任意 8-gram 交集的题对：**2056**
- 最大重叠：**1.0000**；在有交集的题对中 p50=0.424 p90=0.606 p99=0.688（其余题对为 0）
- 单题「与最近邻的最大重叠」：p50=0.000 p90=0.562 p99=0.758 max=1.000
- **>0.8 的对数：3**
  - 同维：**0**（发布质量线）
  - 新增题之间：**0**

>0.8 的全部题对：

| 重叠 | 题 A | 题 B | 说明 |
|---:|---|---|---|
| 1.000 | 276（knowledge） | 1063（agent） | 跨维复用同一句（不同能力探针） |
| 1.000 | 1027（agent） | 2171（translation） | 跨维复用同一句（不同能力探针） |
| 1.000 | 1039（agent） | 2192（translation） | 跨维复用同一句（不同能力探针） |

其中跨维复用同一句（不同能力探针）3 对，
同维重复 0 对。base 里另有 4 道 domain 与 v3 完全同题，
已在 `DESENSITIZE.md` §4 改写，所以同维 >0.8 为 0。

## 2. 与 SFT 训练集的重叠

目标文件：`/root/autodl-tmp/sft/v3_195k.jsonl`（016 机，只读 SFTP；不 exec、不写远端）。

- 读取方式：**local mirror D:/from-laptop/_v3_195k.jsonl**
- 文件指纹：size **201348544**，lines **189894**，sha256 `f10a4ae4d9605f89…`（完整值见 `contamination.json`）
- 说明：016 远端已用只读 SFTP 核对过同一 sha；本地镜像 `D:/from-laptop/_v3_195k.jsonl` 与该 sha 相同，最终重叠在本地镜像上算。
- SFT prompt 数：**189894**；其中含任一 benchmark 8-gram 的 prompt：**56570**
- benchmark 题：**838**（另有 8 题题面不足 8 字，无法计算 8-gram）；至少命中 1 个 8-gram 的题：**304**（36.3%）
- 逐题 containment：mean=**0.1658**，p50=0.000 p90=0.683 p99=1.000 max=**1.0000**
- containment >0.8：**46** 题；>0.5：**143** 题

containment 最高的题：

| qid | dim | containment | 命中 8-gram / 总数 |
|---:|---|---:|---:|
| 2 | knowledge | 1.000 | 3/3 |
| 7 | knowledge | 1.000 | 12/12 |
| 12 | knowledge | 1.000 | 10/10 |
| 13 | knowledge | 1.000 | 10/10 |
| 26 | knowledge | 1.000 | 12/12 |
| 228 | knowledge | 1.000 | 10/10 |
| 271 | knowledge | 1.000 | 7/7 |
| 275 | knowledge | 1.000 | 6/6 |
| 276 | knowledge | 1.000 | 3/3 |
| 277 | knowledge | 1.000 | 5/5 |

怎么读：SFT 里本就有大量公开知识/法律/公式问答，bench 也考这些，
有 8-gram 交集是**预期**；关键是 containment 高的题是否等于「原题+原答案」。
完整逐题结果见 `contamination.json` 的 `sft.top_items`。

### 2.1 containment >0.8 的 46 题（建议剔除或单列）

这些题在 SFT prompt 里能找到几乎同一句问法，**分数不能当泛化能力**。

| qid | dim | containment |
|---:|---|---:|
| 2 | knowledge | 1.000 |
| 7 | knowledge | 1.000 |
| 12 | knowledge | 1.000 |
| 13 | knowledge | 1.000 |
| 26 | knowledge | 1.000 |
| 228 | knowledge | 1.000 |
| 271 | knowledge | 1.000 |
| 275 | knowledge | 1.000 |
| 276 | knowledge | 1.000 |
| 277 | knowledge | 1.000 |
| 292 | knowledge | 1.000 |
| 1003 | agent | 1.000 |
| 1021 | agent | 1.000 |
| 1041 | agent | 1.000 |
| 1063 | agent | 1.000 |
| 1089 | agent | 1.000 |
| 1096 | agent | 1.000 |
| 1116 | agent | 1.000 |
| 2044 | domain | 1.000 |
| 2045 | domain | 1.000 |
| 2046 | domain | 1.000 |
| 2057 | domain | 1.000 |
| 2058 | domain | 1.000 |
| 2074 | domain | 1.000 |
| 2076 | domain | 1.000 |
| 2082 | domain | 1.000 |
| 90104 | halluc | 1.000 |
| 90108 | halluc | 1.000 |
| 90139 | eq | 1.000 |
| 90155 | english | 1.000 |
| 153 | eq | 0.972 |
| 90154 | english | 0.906 |
| 2166 | english | 0.882 |
| 90180 | english | 0.880 |
| 5 | knowledge | 0.867 |
| 2156 | english | 0.867 |
| 152 | eq | 0.857 |
| 2071 | domain | 0.857 |
| 90179 | english | 0.852 |
| 90157 | english | 0.840 |
| 90181 | english | 0.840 |
| 29 | knowledge | 0.833 |
| 2153 | english | 0.818 |
| 90124 | eq | 0.818 |
| 2168 | english | 0.809 |
| 90129 | eq | 0.806 |

## 3. 与公开语料的污染：无法排除（诚实声明）

我们的 36B 预训练语料含 **OCR 书籍**。如果某道题的答案恰好出现在这些书里，
模型可能不是「推理出来」而是「背出来」的。**这一点无法从这套包里排除**，
因为预训练语料没有公开的逐书溯源。

缓解与边界：

1. 610 里多数是**应用/判断/格式**题（agent 125、safety 49、fmt 15、eq 18、creative 30、
   code 25），不是原文背诵；halluc 14 题专门考「查不到就不编」。
2. 知识题只占 87/610；且判据要关键词/数值，不要求原文。
3. 任何对外报分必须同时写「预训练语料含 OCR 书籍，知识题存在记忆污染风险」。
4. 这份发布物**不声称**是排行榜：它是中文小模型冒烟套件（见 README）。

## 4. 复现

```bash
# 远程只读（密码只从环境变量取）
BENCH_SSH_PASSWORD=... python release/bench610/build/contamination.py --sft remote
# 或本地镜像（与远端同 size；脚本会打印 sha）
python release/bench610/build/contamination.py --sft local
```

## 6. clean 子集（按 C 口径的白名单）

> 由 `build/rewrite_analysis.py` 重算；完整 qid 见 `exclude_qids.txt`。

| 类别 | 题数 | 一例 |
|---|---:|---|
| other_check | 27 | `1` 国内长度最大的河道是哪条？ |
| other_q | 24 | `35` 一箱苹果连箱重 12 千克，卖掉一半苹果后连箱重 7 千克。苹果净重多少千克？ |
| other_gold | 17 | `65` 一件商品原价80元，先涨价25%，再打八折出售。最终售价是多少元？ |
| code_gold | 23 | `181` 给定字符串 t = "python"，写一行代码得到其反转字符串。 |
| agent_gold | 16 | `1021` 可用工具：get_weather(city) 查天气；convert_currency(amount |
| agent_check | 31 | `1021` 可用工具：get_weather(city) 查天气；convert_currency(amount |
| q_english | 58 | `2141` What is the capital of Australia? |
| english_check | 16 | `2143` What does CPU stand for? |
| translation_check | 43 | `2171` 把「合规是底线」翻成英文。 |
| q_translation | 13 | `2180` 把「今天的会议改到下午三点」翻成英文。 |

q-only 残余（非 english/translation）= **64** 道；目标 0，未达。
