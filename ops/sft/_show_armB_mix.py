# -*- coding: utf-8 -*-
"""看 B 版两臂的构成，判断适不适合直接喂 500M（2026-11-13）"""
import json

M = "/root/autodl-tmp/sft/arms500/manifest_B.json"
d = json.load(open(M, encoding="utf-8"))
BEHAV = ("tool_", "format", "refusal", "honesty", "eq", "creative")
for arm, info in d["arms"].items():
    n = info["n"]
    tags = info["tags"]
    nb = sum(v for k, v in tags.items() if any(k.startswith(b) for b in BEHAV))
    print(f"\n{arm}: {n:,} 条 · 泄漏剔除 {info['leak_dropped']} · 行为型 {nb:,} ({nb/n:.1%})")
    for t, c in list(tags.items())[:10]:
        print(f"   {t:<18}{c:>8,}  {c/n:>5.1%}")
