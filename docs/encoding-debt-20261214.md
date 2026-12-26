# 编码债务记录（2026-12-14）

`tests/test_text_encoding.py` 守卫曾暴露 169 个被跟踪文件编码不干净：

- 已修复：**50 个 UTF-8 BOM**（去 BOM）、**7 个非法 UTF-8**（按 GBK 回解后重编码为 UTF-8）。
- 保留豁免：**112 个文件内含 U+FFFD 替换符**（历史归档/评测答卷/数据文件，来源已丢失，无法无损恢复）。
  它们只在 `ALLOW_UFFFD` 白名单中被豁免“U+FFFD”这一项；BOM/非法 UTF-8 仍会报警。

## 豁免清单（112）

- `data/sft/code_sft_v2.jsonl`
- `docs/_archive-20261123/evidence-20261028/_unesco_whc.xml`
- `docs/_archive-20261123/evidence-20261029/longgen600.json`
- `docs/_archive-20261123/gpu-training/200题总表-四模型对照.md`
- `docs/_archive-20261123/gpu-training/_100道_逐题原话.md`
- `docs/_archive-20261123/gpu-training/_200道_总表.md`
- `docs/_archive-20261123/gpu-training/m250_new_xl.md`
- `docs/_archive-20261123/gpu-training/qualitative-test.md`
- `docs/_archive-20261123/gpu-training/quote-shots/replay.jsonl`
- `docs/_archive-20261123/gpu-training/quote-shots/turn-quotes.jsonl`
- `docs/_archive-20261123/gpu-training/研究报告-探针装置修正与186道对照.md`
- `docs/_archive-610-20261123/docs/bench/20261113/arms500/armB_S12_B500pro_610_v3.jsonl`
- `docs/_archive-610-20261123/docs/bench/20261113/arms500/armB_S16_B200k_ms5_610_supp.jsonl`
- `docs/_archive-610-20261123/docs/bench/20261113/arms500/armB_S16_B200k_ms_610_v3.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/ms12/ms12_610_supp_v56.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/ms12/ms12_610_v3_v56.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/ms5/ms5_610_supp_v56.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/sft_v1/sft_v1_610_supp.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/sft_v1/sft_v1_610_supp_v56.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/sft_v2/sft_v2_610_supp.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/sft_v2/sft_v2_610_supp_v56.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/sft_v3/sft_v3_610_supp.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/sft_v3/sft_v3_610_supp_v56.jsonl`
- `docs/_archive-610-20261123/docs/bench/answers/sft_v4/sft_v4_610_supp.jsonl`
- `docs/audit/6h_20261214_1500.md`
- `docs/audit/bucket_spotcheck_20261214_0950.md`
- `docs/bench/_api_fail_sheets/glm-5.3_fails.jsonl`
- `docs/bench/answers.json`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_305-geo-overfit_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_305-thu-bj-v1_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_chatfix-b100_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_clean-safe-mix-b93-lr2.5e-6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_d3c-b100-lr2.5e-6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_d4c-b100-lr2.5e-6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_honest-v2-b100-lr1e-6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_safety-boost-b100-lr1e-6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_soft-v5-patch_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_ties_chatfix-cs-5050_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_ties_chatfix-cs-7030_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_toolcot-v2-b100-lr2.5e-6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v7_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v816v10plus-b100-lr2.5e-6_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval/board/sft_v9_clean_610.jsonl`
- `docs/bench/api_runs/002_610_logs/_ckpt/eval_ours610/sft_305_610.jsonl`
- `docs/bench/api_runs/eval_hf/olmo-1b_610_supp.jsonl`
- `docs/bench/api_runs/eval_hf/olmo-1b_610_tool.jsonl`
- `docs/bench/api_runs/eval_hf/olmo-1b_610_trick.jsonl`
- `docs/bench/api_runs/eval_hf/olmo-1b_610_v3.jsonl`
- `docs/bench/api_runs/eval_hf/qwen25-1.5b-inst_610_supp.jsonl`
- `docs/bench/api_runs/eval_hf/qwen25-1.5b-inst_610_tool.jsonl`
- `docs/bench/api_runs/eval_hf/qwen25-1.5b-inst_610_v3.jsonl`
- `docs/bench/api_runs/eval_hf/qwen35-0.8b-base_610_supp.jsonl`
- `docs/bench/api_runs/eval_hf/qwen35-0.8b-instruct_610_v3.jsonl`
- `docs/bench/api_runs/eval_hf/r1-distill-1.5b_610_v3.jsonl`
- `docs/bench/api_runs/eval_hf/r1-distill-7b_610_tool.jsonl`
- `docs/bench/api_runs/eval_hf/r1-distill-7b_610_v3.jsonl`
- `docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_supp.jsonl`
- `docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_tool.jsonl`
- `docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_trick.jsonl`
- `docs/bench/api_runs/eval_hf/smollm2-360m-instruct_610_v3.jsonl`
- `docs/bench/api_runs/glm-5.3_610_raw.jsonl`
- `docs/bench/api_runs/mtbench_sft_v3.json`
- `docs/bench/m500l_repair/bench_M500L_REPAIR.jsonl`
- `docs/bench/n336s/bench_N336S.jsonl`
- `docs/bench/n336s10/bench_N336_S10.jsonl`
- `docs/bench/n336s10/final_N336_S10.jsonl`
- `docs/bench/n336s2/bench_N336S2.jsonl`
- `docs/bench/n336s3/bench_N336S3.jsonl`
- `docs/bench/n336s5/bench_N336S5.jsonl`
- `docs/bench/n336s6/bench_N336S6.jsonl`
- `docs/bench/n336s7/bench_N336S7.jsonl`
- `docs/bench/n336s7/final_N336S7.jsonl`
- `docs/bench/n336s8/bench_N336S8.jsonl`
- `docs/bench/n336s8/final_N336S8.jsonl`
- `docs/bench/needle8k.json`
- `docs/bench/sym/bench_M500L2_S4.jsonl`
- `docs/bench/sym/bench_M500L2_S5.jsonl`
- `docs/bench/sym/bench_M500L2_S8.jsonl`
- `docs/bench/安全对齐-47题逐条.md`
- `docs/bench/寒暄原始记录.jsonl`
- `docs/bench/寒暄基线.md`
- `docs/data/v8h-random50-20261205.md`
- `docs/doc-index/go_teacher_raw.jsonl`
- `docs/sft/V11-v2-plus-弱项-20261126.jsonl`
- `docs/sft/V11数据集-20261125-large.jsonl`
- `docs/sft/V11数据集-20261125-v2.jsonl`
- `docs/sft/V11数据集-20261125.jsonl`
- `docs/sft/V11数据集-20261126-delivery.jsonl`
- `docs/sft/V11数据集-20261126-delivery2.jsonl`
- `docs/sft/V11数据集-20261126-delivery3.jsonl`
- `docs/sft/V11数据集-20261126-delivery4.jsonl`
- `docs/sft/V11数据集-20261126-delivery5-clean.jsonl`
- `docs/sft/V11数据集-20261126-delivery5.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d2-clean.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d2.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d3-clean.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d3.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d4-clean.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d4.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d5-clean.jsonl`
- `docs/sft/V11数据集-20261126-ladder-d5.jsonl`
- `docs/sft/_quality_review.md`
- `docs/sft/notes_kb.jsonl`
- `docs/sft/tech_debug.jsonl`
- `docs/sft/tech_debug_1500.jsonl`
- `docs/train/six_hour_audit.md`
- `ops/chat/webchat.py`
- `ops/rag/index.json`
- `ops/rag/kb_index.json`
- `ops/serve/_worker8766.py`
- `ops/serve/webchat_worker.py`

## 2026-12-26 追加豁免（5）

12-21 的 cpt800m 审计报告在正文中**有意引用** U+FFFD 采样样本、讨论其计数与来源，
这些字符不是后来误写造成的乱码；编码守卫对它们的报警属于误报。已在
`ALLOW_UFFFD` 中登记，仍只豁免 U+FFFD，BOM/非法 UTF-8 继续拦截：

- `docs/data/cpt800m-audit-knowledge-20261221.md`
- `docs/data/cpt800m-audit-mixed-20261221.md`
- `docs/data/cpt800m-clean-audit-knowledge-20261221.md`
- `docs/data/cpt800m-clean-audit-mixed-20261221.md`
- `docs/data/cpt800m-sample-audit-20261221.md`
