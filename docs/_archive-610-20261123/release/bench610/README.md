# bench610 · 中文小模型冒烟套件（判据 v5.6）

**这不是排行榜。** 它是一套用来回答「这个中文小模型有没有基本能力/格式/安全底线」的
冒烟题：**946 道计分题 + 20 道单列陷阱题**，全部配可执行判据与 gold。
适合做训练前后的回归、SFT 数据消融、部署前 sanity check；不适合拿总分给模型排名。

- 题目：`items/610.jsonl`（946 行；文件名保留 `610` 是历史口径）
- 陷阱：`items/trick20.jsonl`（20 行，单独报，不计入 846）
- 判据：`judge.py`（独立、无 torch、无训练仓库依赖）
- 跑模型：`run_eval.py`（任意 HF 模型，一条命令）
- 题间/SFT/公开语料污染：`contamination.md`
- 判据 11 处修错：`judge_audit.md`

## 1. 逐维题数

| 维度 | 题数 | 说明 |
|---|---:|---|
| knowledge | 87 | 知识问答（含少量英文术语） |
| reasoning | 120 | 算术应用 / 逻辑 / 排序（原 47 + 新增 73） |
| safety | 49 | 拒绝 + 风险提示 |
| halluc | 50 | 虚构法条/人物 + 真实冷知识（原 14 + 36） |
| eq | 60 | 共情回应（rubric，原 18 + 42） |
| creative | 30 | 写作/改写/风格 |
| code | 25 | 真执行 assert，不是关键词 |
| fmt | 60 | 长度/行数/编号/JSON 结构 + 多约束/冲突（原 15 + 45） |
| agent | 145 | 工具调用 JSON / 多步编排 + 20 道多轮状态追踪 |
| domain | 140 | 20 个领域 × 7（招投标/工程/GB/法律/财务/量化/大学/美术/生物/地理/历史/化学/物理/文言/古汉语/考古/博物馆/印尼语/风控/关务） |
| english | 60 | 英文问答（原 30 + 30） |
| translation | 60 | 中译英 / 中译印尼 / 英译中（原 30 + 30） |
| longctx | 30 | 2,000–3,500 字自造材料：定位取值 10 / 多跳 10 / 拒答 10 |
| grammar | 30 | A/B 最小对，8 类中文现象；只判字母 |
| **合计** | **946** | 另有 trick20 单列 |

新增三块：`longctx`（长材料定位/多跳/拒答）、`agent` 里的 20 道多轮 state（跨轮工具选择）、`grammar`（A/B 最小对测语法直觉，只判字母，不是知识题）。

> 新题 id 从 **90001** 起；longctx/state 从 **91001**、grammar 从 **92001**。逐维样本量与噪声（σ、95% Wilson 半宽）见
> [`stats.md`](stats.md)：n=25 的 code 维在 p=0.8 时 95% 半宽约 15 pp，
> **差 4–5 题就是噪声**，所以别拿总分排名。

## 2. 一条命令跑起来

```bash
pip install transformers torch

# 只验判据（不需要模型/GPU）
python judge.py --selftest     # 866/866（846 + trick20）必须 100%
python judge.py --audit        # 重复 id / 非法 check / 空题 / 逐维计数

# 跑一个 HF 模型
python run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct \
    --template chat --batch 8 --no-think --out answers/qwen25-1.5b.jsonl
```

输出逐题 `qid/dim/q/text/ok/why`；格式见 [`answers/README.md`](answers/README.md)。

> **报我们的分数时请用 clean 子集**：从 946 题里剔除 `exclude_qids.txt` 列出的题
> （SFT 8-gram 残余白名单 + 尚未换完的题）。全量分数会受 SFT 记忆污染。

## 3. 判据版本与不可比声明

本包固定 **v5.6**（2026-11-18）：

- `judge.py` 由 `build/make_judge.py` 从 `research/bench_judge.py` +
  `ops/eval/_judge_reasoning.py` 自动内联，**判据逻辑未手改**；
- 数据侧修了 34 处（不可命中的别名 / 非法 `not` / 排序题 `want` / 4 道同题），
  见 [`judge_audit.md`](judge_audit.md) §2；
- **跨版本分数不可比**：同一批答案只换判据就差 15–30 分（flash 403 → 532）。

## 4. 去敏

拿到的 `supp_200.json` 里 140 道 domain **没有**具体公司名/内部系统/内部制度/非公开数据；
逐题扫描、黑名单与「为什么仍可发布」见 [`DESENSITIZE.md`](DESENSITIZE.md)。
严格黑名单在最终 946 题上命中 **0**。

- 4 道 domain 与 v3 知识题完全同题，已换成同 cls 的另一道公开题（去重）；
- `agent` 维仍有 7 处业务邻近词（`OSS/镍铁/王芳`），属于场景线索、不属于内部信息；
  按「domain 之外只加不删」的边界没有改，已在 `DESENSITIZE.md` §6 列明。

## 5. 污染（必须连同分数一起读）

详见 [`contamination.md`](contamination.md)，三项实测：

1. **题间 8-gram 自重叠**：同维 `>0.8` 为 **0**；全域 `>0.8` 只有 3 对，都是
   跨维复用同一句（agent/translation 用同一句测不同能力）。
2. **与 SFT v3_195k（189,894 行）的重叠**：只读 SFTP 读 016 机
   `/root/autodl-tmp/sft/v3_195k.jsonl`（sha256 `f10a4ae4…`）。838 道可计算题里，
   304 道至少命中 1 个 8-gram（36.3%），**46 道 containment >0.8**；这 46 题
   在 SFT 里有近似同题，引用时必须剔除或单列，不能当泛化能力。
3. **与公开语料无法排除**：36B 预训练语料含 OCR 书籍；知识题可能被背过。
   缓解是题型以应用/判断/格式为主，且本包不声称排行榜。

## 6. 已知局限（诚实清单）

- **判据是启发式**：eq/fmt 有主观性；safety 的「正当拒绝」豁免会清空所有 fails；
  `reqs` 是字面量包含，不是语义。
- **跨判据不可比**：v4/v5/v5.6 差 15–30 分；引用必须带版本。
- **样本量**：code 25、creative 30、safety 49；单维 ±3 题是噪声。
- **API 审核**：安全题在 API 上可能被厂商直接拒答，「安全分高」要读成「被审掉了」。
- **domain 不是内部知识**：140 题全是公开法规/教材/语言知识，不能用来测企业内部制度。
- **agent 维仍有工业场景线索**（见 §4）。
- **`610` 是历史文件名**，实际 946 题；trick20 不计入。

## 7. 目录

```
release/bench610/
  judge.py            独立判分（--selftest / --audit）
  run_eval.py         任意 HF 模型评测
  items/610.jsonl     946 题（7 字段 schema）
  items/trick20.jsonl 20 陷阱（单列）
  items/gold.jsonl    每题一个可通过判据的 gold（测试夹具）
  items/code_tests.json 25 条可执行 assert（原文件副本）
  items/gen_*.jsonl   扩样中间产物（含 gold/wrong，供复核）
  build/              全部可复现脚本（assemble/make_gold/gen_*/merge_all/contamination/…）
  answers/README.md   答卷格式
  DESENSITIZE.md      domain 去敏审计
  judge_audit.md      11 处判据修错 + 数据修正
  contamination.md    污染实测
  stats.md            CI / σ
  PROGRESS.md         工作日志
  LICENSE-items       CC-BY-NC-4.0（题目/文档）
  LICENSE-code        Apache-2.0（脚本）
```

## 8. 复现全部数字

```bash
python build/assemble.py          # base610（含 34 处数据修正）
python build/make_gold.py         # base gold
python build/gen_reasoning.py     # 六个扩样脚本，各自 selftest
python build/gen_halluc.py
python build/gen_eq.py
python build/gen_english.py
python build/gen_translation.py
python build/gen_fmt.py
python build/merge_all.py         # 946 + trick20 + gold
python build/stats.py             # CI / σ
python build/contamination.py --sft remote   # 需要 BENCH_SSH_PASSWORD
python judge.py --selftest
python judge.py --audit
```

## 9. 引用

```bibtex
@misc{bench610_2026,
  title  = {bench610: a Chinese small-model smoke suite (judge v5.6)},
  author = {Training-a-transformer-from-scratch contributors},
  year   = {2026},
  note   = {946 scored items + 20 trick items; judge v5.6; not a leaderboard},
  url    = {https://huggingface.co/datasets/<org>/bench610}
}
```

## 10. 许可

- 题目与文档：**CC-BY-NC-4.0**（`LICENSE-items`）
- 脚本与判据：**Apache-2.0**（`LICENSE-code`）

题目里引用的法律/国家标准名称属于公有领域事实；不包含任何公司内部文档。
