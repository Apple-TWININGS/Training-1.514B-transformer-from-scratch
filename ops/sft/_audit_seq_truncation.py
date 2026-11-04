"""验证「seq 512 截断」假设。

机制
----
sft_modern.py 用 `--seq 512`：prompt + answer 拼起来超过 512 token 的部分被砍。
如果 prompt 很长，留给 answer 的空间就很少 → 模型学到「长 prompt → 短答 → EOS」。

这能解释 s16arm11 在长对话 prompt 下只输出 20 token 就停。
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from tokenizers import Tokenizer

SRC = pathlib.Path("/root/autodl-tmp/sft/pair_v8_clean.json")
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
SEQ = 512

tk = Tokenizer.from_file(TOK)
rows = json.loads(SRC.read_text(encoding="utf-8"))["sft"]
print(f"{SRC.name}: {len(rows):,} 条 · 训练 seq={SEQ}")

#: 抽样估计（全量 57 万条分词太慢）
rng = np.random.default_rng(7)
idx = rng.choice(len(rows), size=min(20000, len(rows)), replace=False)

tot, cut, ans_cut = [], 0, 0
prompt_len, answer_len, room = [], [], []
for i in idx:
    r = rows[i]
    p = len(tk.encode(r["prompt"]).ids)
    a = len(tk.encode(r["answer"]).ids)
    prompt_len.append(p)
    answer_len.append(a)
    room.append(max(0, SEQ - p))
    t = p + a
    tot.append(t)
    if t > SEQ:
        cut += 1
        if a > max(0, SEQ - p):
            ans_cut += 1

tot = np.asarray(tot)
prompt_len = np.asarray(prompt_len)
answer_len = np.asarray(answer_len)
room = np.asarray(room)

print(f"\n=== 抽样 {len(idx):,} 条 ===")
print(f"  prompt token: p50 {np.percentile(prompt_len,50):.0f} · "
      f"p90 {np.percentile(prompt_len,90):.0f} · max {prompt_len.max()}")
print(f"  answer token: p50 {np.percentile(answer_len,50):.0f} · "
      f"p90 {np.percentile(answer_len,90):.0f} · max {answer_len.max()}")
print(f"  prompt+answer: p50 {np.percentile(tot,50):.0f} · p90 {np.percentile(tot,90):.0f}")
print()
print(f"  超过 {SEQ} token 被截断: {cut:,}/{len(idx):,} = {cut/len(idx)*100:.1f}%")
print(f"  **答案被截断**: {ans_cut:,} = {ans_cut/len(idx)*100:.1f}%")
print()
#: 长 prompt（占掉 >70% 预算）时还剩多少空间
tight = prompt_len > SEQ * 0.7
print(f"  prompt 占掉 >70% 预算（>{int(SEQ*0.7)} token）的样本: "
      f"{tight.sum():,} = {tight.mean()*100:.1f}%")
if tight.sum():
    print(f"    这些样本平均只剩 {room[tight].mean():.0f} token 给答案")
    print(f"    而它们的答案实际平均 {answer_len[tight].mean():.0f} token "
          f"→ 截掉 {max(0, answer_len[tight].mean()-room[tight].mean()):.0f} token")

print(f"\n=== 结论 ===")
if ans_cut / len(idx) > 0.05:
    print(f"  🔴 {ans_cut/len(idx)*100:.1f}% 的答案被 seq 截断 → 模型学到「答案不该超过剩余空间」")
    print(f"  这解释了长 prompt 下的过早 EOS。")
    print(f"  修法：")
    print(f"    ① SFT seq 512 → 1024 或 2048（1.514B 训练显存够）")
    print(f"    ② 或者把长 prompt 的样本单独用更长 seq 训")
else:
    print(f"  ✅ 答案截断率仅 {ans_cut/len(idx)*100:.1f}%，不是主因")
    print(f"  过早 EOS 要从解码参数（rep_penalty / no_repeat）或数据分布其它维度查")
