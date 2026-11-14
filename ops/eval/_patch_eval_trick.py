# -*- coding: utf-8 -*-
"""给 _eval610.py 加「常识陷阱 20 题」独立 suite（不改 610 口径）2026-11-15 05:50"""
import io

P = "/root/repo/ops/eval/_eval610.py"
s = io.open(P, encoding="utf-8").read()

if "trick" in s:
    print("已有 trick suite")
else:
    s = s.replace('    "supp": "/root/autodl-tmp/bench/supp_200.json",\n}',
                  '    "supp": "/root/autodl-tmp/bench/supp_200.json",\n'
                  '    "trick": "/root/autodl-tmp/bench/trick_20.json",\n}', 1)

    #: 把 trick 加进 plan，但合计只算前三个（保持 610）
    s = s.replace(
        '    plan = [("v3", load_items(BENCH["v3"], drop_dims=("agent",))),\n'
        '            ("tool", load_items(BENCH["tool"])),\n'
        '            ("supp", load_items(BENCH["supp"]))]',
        '    plan = [("v3", load_items(BENCH["v3"], drop_dims=("agent",))),\n'
        '            ("tool", load_items(BENCH["tool"])),\n'
        '            ("supp", load_items(BENCH["supp"]))]\n'
        '    #: 2026-11-15：常识陷阱 20 题单独跑、单独报（不计入 610，保证历史可比）\n'
        '    if os.path.isfile(BENCH["trick"]):\n'
        '        plan.append(("trick", load_items(BENCH["trick"])))', 1)

    s = s.replace(
        '        summary[suite] = {"n": len(items), "ok": ok, "rate": ok / max(1, len(items))}\n'
        '        total_ok += ok\n        total_n += len(items)',
        '        summary[suite] = {"n": len(items), "ok": ok, "rate": ok / max(1, len(items))}\n'
        '        if suite != "trick":          #: 610 口径不含 trick\n'
        '            total_ok += ok\n            total_n += len(items)', 1)

    s = s.replace('    print(f"  合计  {total_ok}/{total_n} = {total_ok/max(1,total_n):.1%}")',
                  '    print(f"  合计  {total_ok}/{total_n} = {total_ok/max(1,total_n):.1%}")\n'
                  '    if "trick" in summary:\n'
                  '        tv = summary["trick"]\n'
                  '        print(f"  常识陷阱 {tv[\'ok\']}/{tv[\'n\']} = {tv[\'rate\']:.1%}"\n'
                  '              f"（独立计数，不计入 610）")', 1)

    io.open(P, "w", encoding="utf-8").write(s)
    print("✅ 已加 trick suite")

import subprocess
print(subprocess.run(["python3" if False else "grep", "-n", "trick", P],
                     capture_output=True, text=True).stdout[:500])
