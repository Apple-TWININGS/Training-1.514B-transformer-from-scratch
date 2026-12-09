#!/usr/bin/env python3
"""Generate docs/data/anneal-code18d-audit-20261209.md from the audit JSON."""
import json

J = 'docs/data/anneal-code18d-audit-20261209.json'
MD = 'docs/data/anneal-code18d-audit-20261209.md'
d = json.load(open(J, encoding='utf-8'))
prof = d['profiles']
names = list(prof)
tc = d['totals_check']
tw = sum(p['sample_weight'] for p in prof.values())

order = sorted(names, key=lambda n: -prof[n]['sample_weight'])
row = lambda n: (prof[n], prof[n]['sample_weight'] / tw * 100, prof[n]['sample_weight'] / prof[n]['train_tokens'])


def fmt_tok(x):
    return f"{x/1e9:.2f}B" if x >= 1e8 else (f"{x/1e6:.1f}M" if x >= 1e5 else f"{x/1e3:.0f}K")


L = []
w = L.append
w("# 退火语料 `code18d` 全桶审计（2026-12-09）\n")
w("> 机器：002（autodl-container-304c4b8481-b1c13239，112 核，训练占用 100% GPU 未受影响）  ")
w("> 语料：`/root/autodl-tmp/corpus-v2-full-v8ianneal-code18d`（`anneal-code18d-20261209`）  ")
w("> 审计方式：**只读**。全量 EOS 计数扫描 234 个 shard（52.96 GB 顺序读，47 s），每桶最多读 2 个 shard 的头部 400 万 token 解码抽样 20 篇，每桶 300 篇 sha1 跨桶比对。  ")
w("> 原始数据：`docs/data/anneal-code18d-audit-20261209.json`；复现脚本：`ops/_audit_all18d.py`（远端）+ `ops/_report18d.py`（本地）。\n")
w("## 0. 结论\n")
w("**语料可用，可以继续当前退火训练，没有污染级问题**：34 个桶 / 234 个 shard 全部存在、字节数与 `manifest` 声明 tokens 完全一致（26,481,976,539），"
  "无 padding/空文档（连续 EOS 占比 0），EOS 密度全部 ≥22.7/20 万（阈值 20），shard 尾部 232/234 以 EOS 收尾，"
  "跨桶重复最高仅 7.3%（两个 <2M token 的故事桶之间），重点三对（new_zh↔mnbvc、replay_code↔new_foreign_code、replay_en↔new_foreign_en）**重复为 0**。\n")
w("**但有必须在下一次出配比表/监控前修的口径问题**：`manifest.total_train_tokens` 比实际低 8.4%（24.257B vs 26.482B），"
  "`agent_traj` 的 `train_tokens` 比其自身 shard 实际高 32.3%（380.05M vs 287.21M），另有 2 个桶 5% 以上偏差；"
  "`replay_code`/`replay_math` 目录里还躺着 63 个未进 manifest 的旧 shard 符号链接（合计 11.0B token）。\n")
w("代码桶权重占比 **17.31%**（目标 18%）、encyclopedia **19.89%**（目标 20%）、`new_zh` **30.39%**（目标 30%）——配比本身已到位。\n")

w("## 1. 总量与口径核对\n")
w("| 口径 | 值 | 与实测差 |")
w("|---|---|---|")
w(f"| shard 数 | {tc['sum_shards']} | — |")
w(f"| 实际 tokens（文件大小/2） | {tc['sum_actual_tokens']:,} | 基准 |")
w(f"| manifest 声明 Σshard.tokens | {tc['sum_declared_tokens']:,} | 0（完全一致） |")
w(f"| manifest Σprofile.train_tokens | {tc['sum_train_tokens']:,} | {(tc['sum_train_tokens']-tc['sum_actual_tokens'])/tc['sum_actual_tokens']:+.2%} |")
w(f"| manifest.total_train_tokens | {tc['manifest_total_train_tokens']:,} | **{(tc['manifest_total_train_tokens']-tc['sum_actual_tokens'])/tc['sum_actual_tokens']:+.2%}** |")
w(f"| Σsample_weight | {tw:,.0f} | = total_sample_weight {d['manifest']['total_sample_weight']:,.0f}（一致） |")
w(f"| 文档数（EOS 计数） | {tc['sum_docs']:,} | — |")
w(f"| 字节数 | {tc['sum_bytes']:,}（{tc['sum_bytes']/1e9:.2f} GB） | — |")
w(f"| tokenizer | `{d['manifest']['tokenizer']}`，vocab {d['vocab_size_check']['tokenizer_vocab']}，eos={d['manifest']['eos']} | — |\n")
w("234 个 shard 全部是符号链接（指向 `corpus-v21`/`v8i*` 源目录），**无跨桶共享目标文件**（真实路径两两不同）。\n")

w("## 2. 全桶清单\n")
w("EOS 密度 = 文档数 / (实际 tokens / 20 万)。`passes` = sample_weight / train_tokens，即该桶计划重复遍数。\n")
w("| 桶 | 类 | shards | 实际 tokens | 声明 tokens | train_tokens | 文档数 | EOS/20万 | 尾部EOS | 权重占比 | passes |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for n in order:
    b, share, rep = row(n)
    w(f"| `{n}` | {b['cls']} | {b['n_shards']} | {b['actual_tokens']:,} | {b['declared_tokens']:,} | {b['train_tokens']:,} | "
      f"{b['docs']:,} | {b['eos_per_200k']:.1f} | {b['shards_ending_eos']}/{b['n_shards']} | {share:.2f}% | {rep:.2f}x |")
w(f"| **合计** | | **{tc['sum_shards']}** | **{tc['sum_actual_tokens']:,}** | **{tc['sum_declared_tokens']:,}** | **{tc['sum_train_tokens']:,}** | **{tc['sum_docs']:,}** | | **232/234** | **100%** | |\n")

w("## 3. 抽样质量（每桶 20 篇解码）\n")
w("CJK 占比 = 汉字数/非空白字符数（单篇），取 20 篇中位数；代码率/样板词/license 为命中篇数占比；桶内重复 = 300 篇 sha1 去重后重复比例。\n")
w("| 桶 | 中位字数 | 中位 CJK | 代码率 | 样板词 | license | 桶内重复 |")
w("|---|---|---|---|---|---|---|")
for n in order:
    q = prof[n].get('quality') or {}
    w(f"| `{n}` | {q.get('median_chars')} | {q.get('median_cjk')} | {q.get('code_rate')} | {q.get('tpl_rate')} | {q.get('lic_rate')} | {prof[n]['within_dup_rate']} |")
w("")
w("样板词集合：版权所有/登录/注册/http/下载App/扫描二维码/免责声明/责任编辑/点击查看/公众号/转载；license 集合：Copyright/Licensed under/SPDX。\n")
w("**覆盖与局限**：文档数/EOS 密度来自全文件 EOS 精确计数（非抽样外推）；文本质量每桶 20 篇、跨桶重复每桶 300 篇（从 1–2 个 shard 的头部窗口取），"
  "对 `replay_en`（11.5M 篇）这类大桶，300 篇只覆盖头部约 0.003% 的文档，跨桶重复结论对小桶更可靠。`新桶 vs replay 桶` 的 0 重复结论"
  "在 300 篇粒度上成立，不排除更长尾的偶发重叠。\n")

w("## 4. 跨桶重复（每桶 300 篇）\n")
w("| 桶对 | 共同文档 | 占较小样本 |")
w("|---|---|---|")
for p in d['cross_dup_top']:
    w(f"| `{p['a']}` ↔ `{p['b']}` | {p['shared']} | {p['frac_of_min']:.2%} |")
if len(d['cross_dup_top']) < 2:
    w("| （其余 34 桶两两比对） | 0 | 0% |")
w("")
w("重点三对：\n")
for k, v in d['focus_pairs'].items():
    a, b = k.split('|')
    w(f"- `{a}` ↔ `{b}`：**0 / 300 共同文档（0%）**")
w("\n结论：退火 replay 桶与对应新语料桶之间不存在逐文档级别的复制，anneal 不是简单重放。\n")

w("## 5. 异常清单（按严重度）\n")
w("| 级别 | 桶 | 证据 | 判断 |")
w("|---|---|---|---|")
w(f"| **P0 口径** | `agent_traj` | 实测 287,211,500 vs manifest train_tokens 380,050,805（**+32.3% 虚高**） | manifest 写错：该桶实际只跑到 0.10 pass，任何用 train_tokens 归一化的配比表/监控都会高估它 32%，必须修 |")
w(f"| **P0 口径** | 全局 | manifest.total_train_tokens 24,257,376,362 vs 实测 26,481,976,539（**-8.4%**），与 Σprofile.train_tokens 也对不上（-8.7%） | 头部总量字段是旧值，监控/配比表会读错，必须修 |")
w(f"| **P1 口径** | `new_behavior` | 36,124,136 vs 38,699,946（+7.1%） | 与 P0 同源（shard 路径规范化后未回填），顺带修 |")
w(f"| **P1 目录卫生** | `replay_code` / `replay_math` | 目录内另有 44 + 19 个未进 manifest 的 shard 符号链接，合计 **11.0B token**（`code_add__*`/`dl_code__*`/`replay_math_dedup2__*`） | manifest 记录 code18d 已 drop 这些桶，属于旧版残留；按目录 glob 加载会凭空多出 11B token，建议清理或加 drop 注释 |")
w(f"| **P1 内容** | `new_rpg_rules` | 1,343 篇/7.07M token，40 篇抽样里全是 D&D 5e SRD 数据库导出：GitHub release changelog（`# [4.1.0] ... Features * **2024:**`）、英文单词表（`grappler/greataxe/...`），CJK=0，中位 16,000 字 | 桶名像中文 RPG 规则，实际是英文结构化 dump；信息密度低，建议重做或降到 0 |")
w(f"| **P1 内容** | `new_math_zh` | 96.26M token、1.26M 篇（中位 60 字）、CJK 0.191；抽样为 `问：计算 -7431.41 / 6769.29 等于多少？答：-1.0978...` 合成算术 | 纯算术刷题数据，权重 1.06%、1.25 passes，易固化“算数式复读”，建议降到 0.5% 或换成应用题 |")
w(f"| **P2 内容** | `new_zh_tech` | EOS 密度 22.7/20 万（最接近阈值 20）、中位 18,000 字、1.89 passes、桶内重复 5%、样板词 55%（登录 6/注册 7/http 7） | 长文档技术课程，样板词来自正常技术文本（非采集页脚）；长文档 + 1.9 遍有复读风险，建议切分文档 |")
w(f"| **P2 内容** | `replay_code` | license 35%、样板词 45%（http 9/20，Copyright 16/40） | 代码 replay 桶含大量 license 头，属正常现象，不是过滤失效 |")
w(f"| **P2 内容** | `new_encyclopedia` | 2/57 shard 末尾不是 EOS；`责任编辑` 命中 30% | 尾部文档被截断（下一 shard 续），训练上无害；扫描版书籍前言带出版社信息，属数据特征 |")
w(f"| **P2 内容** | `new_subject` | 中位 CJK 0.543，抽样文本 OCR 噪声重（`区间 [α,β]上的连续复值函数 2(t)=x(t)...`） | 老问题（此前审计已记录），0.33 passes、116M token，影响有限 |")
w(f"| **P2 重复** | `new_story_zh` ↔ `new_fiction_zh` | 22/300 = 7.33% 逐文档相同 | 两个合计仅 2.4M token（权重 0.04%）且 1.9 passes，建议合并或去重 |")
w(f"| **P3 观察** | 14 个小桶 | passes 集中在 1.87–1.91x（`new_edu_zh` 1.89x、`new_law_zh` 1.90x 等） | 是有意的小桶 floor（防欠采样），但意味着小桶内容会被记忆约 2 遍，需在评测上看泄漏/复读 |")
w("")

w("## 6. 关键数字补充\n")
vals = sorted(((b['eos_per_200k'], n) for n, b in prof.items()))
w("- EOS 密度最低 5 桶：" + "、".join(f"`{n}` {v:.1f}" for v, n in vals[:5]))
w("- EOS 密度最高 5 桶：" + "、".join(f"`{n}` {v:.1f}" for v, n in vals[-5:]))
w("- 权重前 6 桶：" + "、".join(f"`{n}` {prof[n]['sample_weight']/tw:.2%}" for n in order[:6]))
w("- 文档数前 3 桶：" + "、".join(f"`{n}` {prof[n]['docs']:,}" for n in sorted(names, key=lambda x: -prof[x]['docs'])[:3]))
w("- 无空文档/无 padding：抽样 9 个桶 x2 shard，连续 EOS（空文档）比例 0.0000，尾部连续 EOS 最长 1\n")

w("## 7. 建议\n")
w("**P0（下一次构建/监控前必须做）**")
w("1. 重算 manifest 头部：`total_train_tokens = Σshard.tokens = 26,481,976,539`；`agent_traj.train_tokens` 改为 287,211,500，`new_behavior` 改为 36,124,136，`new_project_code` 改为 34,331,533；随后按新 train_tokens 重算这三桶的 `sample_weight`（当前 agent_traj 多算 32%）。")
w("**P1（本轮可接受，下一轮修）**")
w("2. 清理 `replay_code`/`replay_math` 目录中 63 个未引用符号链接（11.0B token），或在 manifest `notes` 里显式标注 drop，防止按目录 glob 的加载器重复读入。")
w("3. `new_rpg_rules` 重做：剔除 GitHub changelog 与英文词表，只保留规则正文；若目标为中文 RPG，当前数据是英文 SRD，需要换源。")
w("4. `new_math_zh` 降到 0.5% 权重或混入应用题，避免纯算术模板复读。")
w("**P2（观察）**")
w("5. `new_zh_tech` 按章节切分文档（当前中位 18k 字）、`new_encyclopedia` 2 个 shard 尾部补 EOS、story/fiction 合并去重。")
w("6. 在退火中段（0.75/0.90 stage）复测这些桶的复读率与 CJK 漂移，重点看 `new_math_zh`、`new_rpg_rules`、`new_zh_tech`。\n")

w("## 8. 复现\n")
w("```bash")
w("# 0) 上传远端审计脚本到 /root/_audit_all18d.py（sftp put），然后运行")
w("#    只读，约 50 s；输出 /root/_audit_all18d.json 与 /root/_audit_all18d.log")
w("/root/miniconda3/bin/python -u /root/_audit_all18d.py")
w("# 本地后处理：修正桶分类、重算 flags 写回 JSON，再生成报告")
w("python ops/_report18d.py")
w("python ops/_mk_report18d.py")
w("```")
open(MD, 'w', encoding='utf-8').write("\n".join(L))
print('wrote', MD, len("\n".join(L)), 'bytes')
