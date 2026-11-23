# PROGRESS

> 只写 `release/bench610/` 下的文件。每完成一块更新一次。
> 最后更新：2026-11-18

## 已完成

### 1. 盘点 + 骨架（保证任意时刻可发）
- [x] 读 `research/bench_judge.py`（v5.6）+ `ops/eval/_judge_reasoning.py`，确认 10 个合法 check 键。
- [x] `build/assemble.py`：v3 285 + tool 125 + supp 200 = 610；trick20 单列；code_tests 副本。
- [x] `build/make_judge.py`：从仓库两份判据**自动内联**生成独立 `judge.py`
      （不 import 训练代码、不依赖 torch、code_tests 指向包内）；`--selftest`/`--audit`。
- [x] `build/make_gold.py`：630 题 gold（610 + trick20），selftest 100%。

### 2. domain 去敏（任务 1）
- [x] 逐题扫描 140 道 domain：**0 条**含公司名/内部系统/内部制度/非公开数据。
      输入与 `docs/bench/20261113/supp_200.json` sha256 前 16 位相同（`60545445f0419e47`）。
- [x] 不伪造「原题→新题」；改为逐题留痕 + 黑名单脚本；4 道与 v3 完全同题的 domain
      换成同 cls 的另一道公开题（去重）。
- [x] `DESENSITIZE.md`（140 行逐题记录 + 硬黑名单 + 业务邻近词 + 残留风险）。
- [x] 严格黑名单在最终 846 题命中 **0**。

### 3. 判据独立化 + 打包（任务 3）
- [x] `judge.py`：`--selftest` 866/866（846 + trick20）100%；`--audit` 无重复 id/非法 check/空题。
- [x] 数据侧修 34 处：28 个 `clean()` 读不到的别名、3 个非法 `not`、2 个排序 want、4 道同题。
- [x] `build/judge_audit_cases.py`：11/11（11 处修错各配可复现答案）。
- [x] `run_eval.py`：任意 HF 模型；`--help` 可用；`--template chat --batch 8 --no-think`。
- [x] `answers/README.md`、`LICENSE-items`（CC-BY-NC-4.0）、`LICENSE-code`（Apache-2.0）。
- [x] `stats.md`：逐维 n / σ / 95% Wilson 半宽（`build/stats.py` 重算）。
- [x] `contamination.py`：题间 8-gram、SFT v3_195k 只读 SFTP、公开语料声明。
- [x] `README.md`：定位 / 逐维题数 / CI / 局限 / 判据版本 / 引用。

### 4. 扩样（任务 2）
- [x] `reasoning` 47 → **120**（+73）
- [x] `halluc` 14 → **50**（+36）
- [x] `eq` 18 → **60**（+42）
- [x] `english` 30 → **60**（+30）
- [x] `translation` 30 → **60**（+30）
- [x] `fmt` 15 → **40**（+25）
- [x] 其余维度保持：knowledge 87 / safety 49 / creative 30 / code 25 / agent 125 / domain 140。
- [x] 合计 **846** 计分 + 20 trick；新题 id 90001–90236。
- [x] 每个 `gen_<dim>.py` 内置 selftest：gold 必须 pass、1–2 个错答必须 fail；
      8-gram ≥0.8 丢弃、单模板 ≤8；与 base 也去重。

## 验收状态

| 项 | 结果 |
|---|---|
| `judge.py --selftest` | 866/866 = 100% |
| `judge.py --audit` | 无重复 id / 无非法 check / 无空题 |
| 黑名单命中 | 0 |
| `run_eval.py --help` | 可用 |
| git commit | 待做（只 add `release/bench610`） |

## 还没做 / 风险

- **没有 push 到 HF、没有 tag、没有写训练机**（按边界）。
- `agent` 维仍有 7 处业务邻近词（`OSS/镍铁/王芳`），未改（domain 之外只加不删）。
- 与 SFT 有重叠的题**没有剔除**，只在 `contamination.md` 列明；引用方需自行决定是否剔除。
- 判据是启发式：eq/fmt 有主观性，safety 的「正当拒绝」豁免会清空 fails。
- 本包不是排行榜；跨判据版本分数不可比。
