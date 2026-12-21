# cpt800m 第二轮清洗执行记录：wiki（2026-12-21）

> 执行人：audit-knowledge；机器：002；输入只读源 `/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_clean/wiki/clean__part-000..007.bin`；输出新目录 `/root/autodl-tmp/corpus-knowledge-cpt/cpt800m_round2/wiki/`。未修改源目录/manifest、未训练、未 commit；只处理 wiki，未触碰 code/mnbvc/subject/edu/k12。

## 结果

| 项 | 数值 |
|---|---:|
| 输入文档 / token（含 EOS） | 1,187,765 篇 / 1,396,009,829 token（正文 1,394,822,064） |
| 清洗后保留（去重前） | 852,799 篇 / 732,295,307 正文 token |
| 精确去重丢弃 | 65,218 篇 |
| **最终输出** | **787,581 篇 / 700,641,205 正文 token / 701,428,786 token（含 EOS）** |
| 保留率（文档 / 正文 token） | **66.31% / 50.23%**（含 EOS token 50.25%） |
| 分片 | 8 片：`clean__part-000..007.bin`（前 7 片约 91.5M token，末片 60.66M） |
| 若权重维持 320M | epoch = 320M / 701.43M ≈ **0.456 遍**（原 0.229 遍），仍 <1 遍 |

## 校验（全量，全部通过）

- EOS 数 == 文档数 == 787,581；文件大小 == tokens × 2（uint16 LE）；每个 shard 末尾 EOS；无空文档、无开头 EOS。
- 分片 token/文档：`000` 91,536,975/60,735；`001` 91,538,390/95,595；`002` 91,540,998/119,134；`003` 91,537,652/125,295；`004` 91,539,305/126,071；`005` 91,537,347/96,428；`006` 91,539,014/100,243；`007` 60,659,105/64,080。
- 输出目录内的机器可读校验：`_round2_wiki_validation.json`、`_round2_wiki_stats.json`、`_round2_wiki_sample20.json`、`_round2_wiki_run.log`。

## 丢弃原因 Top（按主原因，合计 334,966 篇）

| 原因 | 篇数 | 占输入文档 |
|---|---:|---:|
| `short_after_clean`（清洗后 <200 token） | 218,219 | 18.37% |
| `pure_list`（严格纯列表/无散文） | 68,949 | 5.80% |
| `empty_paren_ge5`（空括号 ≥5） | 34,427 | 2.90% |
| `template_doc`（英文 Template/CSS 文档页） | 5,099 | 0.43% |
| `low_cjk_template_or_non_zh`（CJK/字母 <0.08） | 3,426 | 0.29% |
| `route_diagram`（线路图模板残留） | 2,256 | 0.19% |
| `empty_after_clean` | 1,910 | 0.16% |
| `meta_page`（旧 meta 判据补漏） | 545 | 0.05% |
| `residual_markup`（二次清理后仍残留） | 135 | 0.01% |
| `dup_exact`（去重，单独步骤） | 65,218 | 5.49% |

## 命中/修剪统计

- 原始文本命中（全部 1,187,765 篇）：`had_t2s` 984,453（82.9%）；`had_empty_paren` 595,596（50.1%）；`had_cjk_space` 470,411（39.6%）；`had_tail` 417,958（35.2%）；`had_markup` 334,820（28.2%）。
- 保留文档中的 trim（去重前 852,799 篇口径）：t2s 703,195；CJK 空格归一 354,518；尾段截断 329,721（另 tail_trim2 9）；markup 二次清理 61。
- 实际输出 20 篇抽检：markup/refs/空括号均为 0；cjk_ratio（CJK/字母）均值 0.897、中位 0.965、min 0.4935、max 1.0，≥0.8 的 16/20（另 3 篇 0.5–0.7、1 篇 0.4935，因大量外文译名）；token 均值 497.2 / 中位 358 / min 217 / max 1,713。
- 额外 2,000 篇随机输出抽检：pipe 参数/任意 `|` 行/brace markup/low-CJK(<0.15) 均 0；半空括号 1/2000（0.05%）。

## 实际执行了什么（W1–W8 + 增补）

1. **W1 扩展尾段**：`參見/参见/相關條目/相关条目/參考來源/参考来源/資料來源/资料来源/腳註/脚注/參考書目/参考书目/註記/注記/參考/参考/參考資料/参考资料/參考文獻/参考文献/外部連結/外部链接/外部鏈接/外部链接/註釋/注釋/注释/延伸閱讀/延伸阅读` 独立成行标题起裁到 EOS；t2s 先做再做尾裁，可识别 `参考文獻`/`參考文献` 混写；第二次裁尾兜底。
2. **W2 正文 markup**：HTML 注释删除；`<ref>`/`<references>`/`<gallery>` 删除；thumb/File 行抽 caption；表格块（含嵌套/未闭合）整块删，残留 `|`/`!` 行整行删；`{{…}}` 迭代 4 轮删；Infobox/模板参数行（ASCII key 任意位置、中文 key 行首）删；`[[a|b]]→b`、`[http… label]→label`、HTML entity unescape、`-{zh…}-` 取 variant、`==标题==` 去等号、`thumb|`/`File:` 兜底；清空行/多空格。
3. **W3 空括号**：`（ ）`/`（ ， ）` 删除；`（Kim Min-ki， ）` 半空括号修成 `（Kim Min-ki）`；空括号 ≥5 的 34,427 篇整篇丢。
4. **W4 繁简**：002 miniconda 无 `opencc` 包，故使用**本地 OpenCC 生成的 4,105 字单字 t2s 映射**（`t2s_map.json`）做 C 级 `str.translate`；不是远端完整 OpenCC 库/短语级转换，已在输出 stats 标注。82.9% 原始文档发生转换。
5. **W5 纯列表**：清洗后严格 `pure_list`（≥8 非空行、bullet≥50%、有效散文行≤10%且散文<120字）整篇丢 68,949 篇；list_heavy 但含散文的保留。
6. **W6 空格/空行**：CJK–CJK 空格删（354,518 篇），多空行压成至多 2 个换行，空 bullet 行删。
7. **W7 残余元页/模板**：旧 meta 判据（NS 前缀、`__NOINDEX__`、存废/关注度/维护、Navbox、讨论签名、Lua）补漏 545 篇；英文 `This template/This graph/Template documentation/Documentation subpage` 等 5,099 篇；CSS/JS 模板页并入 template_doc；线路图 `~~`/`\\` 模板页 2,256 篇；CJK 极低（<0.08）文档 3,426 篇。
8. **短页**：清洗后编码 token <200 的文档整篇丢 218,219 篇（最大 drop 类）。
9. **W8 去重**：对清洗后 token 序列做 blake2b-128 全文精确去重，保留输入顺序首篇；丢弃 65,218 篇（去重前保留文档的 7.65%）。未做近重复；跨 shard 全局去重。
10. **安全 gate**：清洗后仍命中结构 markup（`{{`/`}}`/`[[`/`]]`/`{|`/`|}`/`&#…;`/`&nbsp;`/`-{zh-`/`<ref`/`thumb|`/中文 key `|...=` 行等）的，二次清理一次；仍残留的 135 篇整篇丢。

## 耗时

- 最终有效全量运行：启动 11:42:25 → stats/validation 完成 11:47:18，共约 **293 秒（4 分 53 秒）**；其中 48 worker 清洗/编码 pool **286.1 秒**，merge+validate+20 篇抽检约 7 秒。另有第一次全量及中间验证耗时（因修复中文 Infobox/pipe 残留重跑了 cleaner），不计入该数字。
- 机器：002，未使用 GPU；48 个 CPU worker；运行结束清理了 `_r2_wiki_work*` 临时目录（释放约 1.5 GB），只保留输出目录和 `/tmp/knowledge_audit_clean/` 脚本/日志。

## 说明与局限

- 丢弃的 Infobox/表格参数、空括号外文名等**无法从文本中恢复**：这是让语料“干净”的代价；保留内容为可读散文/列表主体 + 少量删除后残留。
- 单字 t2s 映射不是远端 OpenCC 库；可能漏转少数词组/异体字；如需更强繁简统一，可在后续用完整 OpenCC 重转。
- 精确去重去掉了 65,218 篇清洗后完全同 token 的文档（多为模板化/同源条目）；保留第一篇。
- 输出是新的**清洗后 wiki 池**（8 shard）；需要 lead 在最终 manifest 中把 wiki 的 shards 指向 `cpt800m_round2/wiki/clean__part-000..007.bin`、`train_tokens=701,428,786`，并保持或重算 `sample_weight`（若 320M，epoch≈0.456）。

## 本地产物

`.cache/cpt800m-clean-knowledge/`：`r2clean_core.py`（最终规则实现）、`t2s_map.json`、`remote_round2_clean.py`、`_round2_wiki_stats.json`、`_round2_wiki_validation.json`、`_round2_wiki_sample20.json`、`full_rerun.log`、`diag_final_2000.log`。输出目录机器可读 stats/validation/sample20 同名副本。
