# -*- coding: utf-8 -*-
"""修 step0：按 tokens_seen / per_step 反推，而不是用 ckpt 里的旧 step（2026-11-15 06:55）

背景：accum 从 1 改到 8 后 per_step 变大，ckpt 里存的 step(621,000) 是旧口径，
和新的 total_steps(183,105) 不可比，我加的断言因此误报（其实是对的守卫、错的比较）。
"""
import pathlib
import shutil

P = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
s = P.read_text(encoding="utf-8")

if "step0 = int(_tokens_seen // per_step)" in s:
    print("已修过")
else:
    #: 找到 step0 的赋值处
    old = "    step0 = int(ck.get(\"step\", 0))"
    if old not in s:
        #: 保守：打印上下文供人工确认
        import re
        for m in re.finditer(r"^\s*step0\s*=.*$", s, flags=re.M):
            print("现有赋值：", m.group(0).strip())
        raise SystemExit("找不到 step0 赋值处，请人工确认")
    new = ("    #: 2026-11-15：step 只有在 per_step 不变时才有意义。accum/micro/卡数一变，\n"
           "    #: ckpt 里的 step 就是旧口径（这次 accum 1→8 让 total_steps 183,105 < 621,000）。\n"
           "    #: 用 tokens_seen 反推才与 total_steps 同口径。\n"
           "    _tokens_seen = int(ck.get(\"tokens_seen\", 0) or 0)\n"
           "    step0 = (int(_tokens_seen // per_step) if _tokens_seen > 0\n"
           "             else int(ck.get(\"step\", 0)))")
    s = s.replace(old, new, 1)

    #: 断言改成用 token 比较
    old_guard = "    if total_steps <= step0:"
    if old_guard in s:
        s = s.replace(
            "    if total_steps <= step0:\n"
            "        raise SystemExit(\n"
            "            f\"❌ total_steps({total_steps:,}) <= 已训步数({step0:,})：\"\n"
            "            f\"检查 --tokens / micro / seq / accum / 卡数是否与续训点匹配\")\n",
            "    if total_steps <= step0:\n"
            "        raise SystemExit(\n"
            "            f\"❌ total_steps({total_steps:,}) <= 已训步数({step0:,})\\n\"\n"
            "            f\"   已训 token {_tokens_seen/1e9:.2f}B · per_step {per_step:,}\\n\"\n"
            "            f\"   预算 {a.tokens/1e9:.2f}B 太小，或 accum/micro 与续训点不匹配\")\n", 1)
    shutil.copy2(P, P.with_name(P.name + ".bak-step0"))
    P.write_text(s, encoding="utf-8")
    print("✅ 已改成按 tokens_seen 反推 step0")

import subprocess
print(subprocess.run(["grep", "-n", "-A3", "_tokens_seen = int", str(P)],
                     capture_output=True, text=True).stdout)
