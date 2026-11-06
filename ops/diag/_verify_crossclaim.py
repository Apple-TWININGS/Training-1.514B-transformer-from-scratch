# -*- coding: utf-8 -*-
"""核对子智能体报的「硬循环率（distinct3<0.1）」以及 loss 抖动统计。"""
import json
import pathlib
import statistics as st

DIR = pathlib.Path("/root/monitor/rep")
CUT = 0.10

print("=== 硬循环率：贪心样本里 distinct3 < %.2f 的占比 ===" % CUT)
print("  %-8s %-12s %6s %8s %8s" % ("step", "profile", "样本", "硬循环", "占比"))
for f in sorted(DIR.glob("pct_*.json"),
                key=lambda x: int(json.loads(x.read_text(encoding="utf-8"))["step"])):
    d = json.loads(f.read_text(encoding="utf-8"))
    g = [s for s in d["samples"] if s["temp"] <= 1e-6]
    hard = [s for s in g if s["distinct3"] < CUT]
    print("  %-8d %-12s %6d %8d %7.1f%%"
          % (d["step"], f.stem, len(g), len(hard), 100 * len(hard) / max(1, len(g))))
    #: 顺便看这些硬循环是哪些类别
    if hard:
        cats = {}
        for s in hard:
            cats[s["cat"]] = cats.get(s["cat"], 0) + 1
        print("           硬循环类别：%s" % cats)

print("\n=== loss 抖动（每 5000 步取一个点，与子智能体同口径）===")
logj = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
rows = []
for line in logj.read_text(encoding="utf-8").splitlines():
    if line.strip():
        r = json.loads(line)
        if int(r["step"]) % 5000 == 0:
            rows.append((int(r["step"]), float(r["loss"])))
for s, l in rows[-8:]:
    print("  %6d -> %.2f" % (s, l))
vals = [l for _, l in rows]
print("  统计：n=%d 中位 %.2f 最小 %.2f 最大 %.2f" % (len(vals), st.median(vals), min(vals), max(vals)))
low = [(s, l) for s, l in rows if l < 1.0]
print("  loss < 1.0 的点：%s" % (low or "无"))

print("\n=== 训练器是否记录梯度范数 ===")
src = pathlib.Path("/root/repo/ops/train/_train_1b_v2.py").read_text(encoding="utf-8")
n_dev = src.count("clip_grad_norm_")
print("  clip_grad_norm_ 出现 %d 次；返回值是否被接收：%s"
      % (n_dev, "是" if "= torch.nn.utils.clip_grad_norm_" in src
         or "gn = " in src else "**否（返回值被丢弃）**"))
