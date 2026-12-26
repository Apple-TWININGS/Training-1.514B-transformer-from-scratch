# -*- coding: utf-8 -*-
"""修 step0：用 tokens_seen/per_step 反推（正确锚点版）2026-11-15 07:05"""
import pathlib
import shutil
import subprocess

P = pathlib.Path("<HOME>/repo/ops/train/_train_1b_v2.py")
s = P.read_text(encoding="utf-8")

if "step0 = (int(seen // per_step)" in s:
    print("已修过")
else:
    old = ('        step0, seen = int(blob.get("step", 0)), int(blob.get("tokens_seen", 0))\n'
           '        say(f"续训：step {step0} · 已看 {seen / 1e9:.2f}B token")')
    assert old in s, "找不到续训赋值块"
    new = ('        step0, seen = int(blob.get("step", 0)), int(blob.get("tokens_seen", 0))\n'
           '        say(f"续训：ckpt step {step0} · 已看 {seen / 1e9:.2f}B token")')
    s = s.replace(old, new, 1)

    #: 在 per_step 定义之后立刻按 token 反推
    anchor = "    per_step = a.micro * a.seq * world * a.accum\n"
    assert anchor in s
    fix = anchor + (
        "    #: 2026-11-15：step 只有 per_step 不变时才有意义。accum 1→8 后 ckpt 的 step(621,000)\n"
        "    #: 是旧口径，与新 total_steps(183,105) 不可比 —— 用 tokens_seen 反推。\n"
        "    if seen > 0:\n"
        "        _step_from_tokens = int(seen // per_step)\n"
        "        if _step_from_tokens != step0:\n"
        "            say(f\"  ⚠️ per_step 变了（{per_step:,}）：step0 {step0:,} → {_step_from_tokens:,}\"\n"
        "                f\"（按已看 {seen/1e9:.2f}B token 反推）\")\n"
        "        step0 = _step_from_tokens\n")
    s = s.replace(anchor, fix, 1)

    old_guard = ("    if total_steps <= step0:\n"
                 "        raise SystemExit(\n"
                 "            f\"❌ total_steps({total_steps:,}) <= 已训步数({step0:,})：\"\n"
                 "            f\"检查 --tokens / micro / seq / accum / 卡数是否与续训点匹配\")\n")
    new_guard = ("    if total_steps <= step0:\n"
                 "        raise SystemExit(\n"
                 "            f\"❌ total_steps({total_steps:,}) <= 已训步数({step0:,})；\"\n"
                 "            f\"已看 {seen/1e9:.2f}B / 预算 {a.tokens/1e9:.2f}B，\"\n"
                 "            f\"per_step {per_step:,}（检查 --tokens 或 accum/micro）\")\n")
    if old_guard in s:
        s = s.replace(old_guard, new_guard, 1)

    shutil.copy2(P, P.with_name(P.name + ".bak-step0"))
    P.write_text(s, encoding="utf-8")
    print("✅ 已修 step0（按 token 反推）")

print(subprocess.run(["grep", "-n", "-A5", "_step_from_tokens", str(P)],
                     capture_output=True, text=True).stdout[:600])
