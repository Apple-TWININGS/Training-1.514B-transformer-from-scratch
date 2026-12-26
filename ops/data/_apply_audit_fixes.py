# -*- coding: utf-8 -*-
"""按审计结论修配额/桶/mix（2026-11-15 07:00）

1. 配额：zh_pro 6→1 epoch、code_gold 下架、instr_seed/books_zh 收敛、zh_web/mnbvc/en_edu 补量
2. BUCKETS：从 wiki 列表删掉 dl_wiki_zh（消除双采）；删掉 code_gold 键
3. mix：以 _mix_v2.json 为底 + 新桶；写到 _mix_v3.json，命令行不再手抄
4. 训练器加启动断言（--tokens 小于已训量 / accum 变化导致 total_steps 太小 → 直接报错）
"""
from __future__ import annotations

import json
import pathlib
import shutil

QUOTA = pathlib.Path("<HOME>/v21/v21_quota_ACTIVE.json")
TR = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
MIX2 = pathlib.Path("<HOME>/repo/ops/train/_mix_v2.json")
MIX3 = pathlib.Path("<HOME>/repo/ops/train/_mix_v3.json")

BY = {
    # 中文通用/知识
    "zh_web": 3_300_000_000, "mnbvc_clean": 4_400_000_000, "wiki": 1_650_000_000,
    "dl_wiki_zh": 500_000_000, "ultrafine_zh": 890_000_000,
    "judgement_zh": 300_000_000, "stem_text": 30_000_000,
    # 中文长文 / 垂直
    "books_zh": 800_000_000, "novel": 600_000_000, "annual_report": 500_000_000,
    "zh_pro": 390_000_000,
    # 英文
    "en_edu": 5_358_000_000, "en_other": 2_000_000_000, "guten_books": 1_613_000_000,
    "parallel_zh_en": 1_465_000_000,
    # 代码（code_gold 下架，0.2B 并进 code_add）
    "code": 4_640_000_000, "dl_code2": 2_000_000_000, "code_add": 2_000_000_000,
    # 数学
    "math": 2_000_000_000, "cot_math": 300_000_000,
    # 对话/指令/印尼
    "dialog": 805_000_000, "instr_seed": 150_000_000, "ind": 309_000_000,
}

total = sum(BY.values())
print(f"新配额：{len(BY)} 桶 · {total/1e9:.3f}B · 步数 {round(total/24576):,}")
assert abs(total - 36_000_000_000) < 1, f"总量不对: {total}"

q = json.loads(QUOTA.read_text(encoding="utf-8"))
q["by_bucket"] = BY
q["note_20261115_audit"] = ("按审计修：zh_pro 2.2→0.39B(1 epoch)、code_gold 下架、"
                            "instr_seed 0.275→0.15B、books_zh 1.1→0.8B、"
                            "zh_web 2.3→3.3B、mnbvc 3.5→4.4B、en_edu 5.02→5.36B、"
                            "code_add 1.8→2.0B")
shutil.copy2(QUOTA, QUOTA.with_name("v21_quota_ACTIVE.json.bak-audit"))
QUOTA.write_text(json.dumps(q, ensure_ascii=False, indent=1), encoding="utf-8")
print("✅ 配额已写（备份 .bak-audit）")

s = TR.read_text(encoding="utf-8")
if '"code_gold": ["code_gold"],' in s:
    s = s.replace('    "code_gold": ["code_gold"],\n', "")
    print("✅ 从 BUCKETS 删掉 code_gold")
if '"wiki": ["wiki_zh", "md_wiki", "wiki2", "dl_wiki_zh"],' in s:
    s = s.replace('"wiki": ["wiki_zh", "md_wiki", "wiki2", "dl_wiki_zh"],',
                  '"wiki": ["wiki_zh", "md_wiki", "wiki2"],')
    print("✅ 从 wiki 列表删掉 dl_wiki_zh（消除双采）")

#: 启动断言
if "total_steps <= step0" not in s:
    anchor = "    for step in range(step0 + 1, total_steps + 1):"
    assert anchor in s
    guard = ("    #: 2026-11-15 审计 P1-8：--tokens 偏小（或 accum/micro 变了导致总步数变小）时，\n"
             "    #: 循环为空 → 进程 exit 0 假成功；或 frac>1 → lr 被夹成 0 全程空转。这里直接硬失败。\n"
             "    if total_steps <= step0:\n"
             "        raise SystemExit(\n"
             "            f\"❌ total_steps({total_steps:,}) <= 已训步数({step0:,})：\"\n"
             "            f\"检查 --tokens / micro / seq / accum / 卡数是否与续训点匹配\")\n"
             "    if total_steps - step0 < 1000:\n"
             "        raise SystemExit(\n"
             "            f\"❌ 只剩 {total_steps - step0:,} 步，太少（历史 15.26B 已训，\"\n"
             "            f\"确认 --tokens 是否写成比 15.26e9 大）\")\n\n")
    s = s.replace(anchor, guard + anchor, 1)
    print("✅ 训练器已加启动断言")
shutil.copy2(TR, TR.with_name(TR.name + ".bak-guard")) if not TR.with_name(TR.name + ".bak-guard").exists() else None
TR.write_text(s, encoding="utf-8")

#: mix v3 = _mix_v2 为底 + 新桶
mix = json.loads(MIX2.read_text(encoding="utf-8"))
d = mix["decay"]
d.update({"code_add": 1.5, "dl_code2": 1.2, "guten_books": 0.8, "en_edu": 1.2,
          "dialog": 2.0})
mix["_comment"] = ("2026-11-15：在 _mix_v2 定稿基础上加入新桶（code_add/dl_code2/"
                   "guten_books/en_edu/dialog）；code_gold 已下架。段边界 0.75/0.93")
MIX3.write_text(json.dumps(mix, ensure_ascii=False, indent=1), encoding="utf-8")
print("✅ 已写 _mix_v3.json")
print(json.dumps(mix["decay"], ensure_ascii=False, indent=1)[:400])
