# -*- coding: utf-8 -*-
"""把 worker 的开片（train-00003.bin.tmp 传上来的那份）截到 state 已核的边界，并核 EOS。

worker 的 state.json 记了 open_shard.tokens = 793,983,755；盘上那份 1,044,634,321 token
里多出来的 250M 是**检查点之后**写的，没有经过四断言 —— 不能直接进语料。

做法：
  ① 截到 2 × 793,983,755 = 1,587,967,510 字节
  ② 末 token 必须是 EOS(1)；不是就往前找最后一个 EOS，截到它后面
  ③ 打印最终 token 数（必须 ≤ state 记的）
"""
import pathlib
import numpy as np

p = pathlib.Path("/root/autodl-tmp/skypile_worker/train-00003.bin")
STATE_TOKENS = 793_983_755
target_bytes = STATE_TOKENS * 2

size = p.stat().st_size
print(f"原始 {size:,} B = {size//2:,} token")
if size > target_bytes:
    with open(p, "r+b") as f:
        f.truncate(target_bytes)
    print(f"截到 {target_bytes:,} B = {target_bytes//2:,} token")

with open(p, "rb") as f:
    f.seek(-2, 2)
    last = np.frombuffer(f.read(2), dtype=np.uint16)[0]
print("末 token =", int(last))

if int(last) != 1:
    #: 往前按 8MB 块找最后一个 EOS
    found = None
    pos = target_bytes
    with open(p, "rb") as f:
        while pos > 0 and found is None:
            step = min(8 * 1024 * 1024, pos)
            pos -= step
            f.seek(pos)
            blk = np.frombuffer(f.read(step), dtype=np.uint16)
            idx = np.flatnonzero(blk == 1)
            if len(idx):
                found = pos + int(idx[-1]) * 2 + 2
    if found is None:
        raise SystemExit("❌ 找不到 EOS，不能截")
    with open(p, "r+b") as f:
        f.truncate(found)
    print(f"末 token 不是 EOS → 截到最后一个 EOS：{found:,} B")
    with open(p, "rb") as f:
        f.seek(-2, 2)
        print("新的末 token =", int(np.frombuffer(f.read(2), dtype=np.uint16)[0]))

size = p.stat().st_size
print(f"最终 {size:,} B = {size//2:,} token")
