"""给 _train_1b_stream.py 打 no_sync 补丁：梯度累积时只在最后一个 micro-batch 做 all-reduce。

为什么
------
DDP 默认**每个 backward 都 all-reduce 一次**。accum=2 时每步会同步两次，
而 019 的 GPU0↔GPU1 是 SYS 拓扑（无 NVLink，实测 12.1 GB/s），通信很贵。
用 `ddp.no_sync()` 包住前 accum-1 个 micro-batch，每步只同步一次 → 通信量减半。
"""
from __future__ import annotations

import ast
import pathlib

P = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\ops\train\_train_1b_stream.py")
s = P.read_text(encoding="utf-8")

old = """        for _ in range(a.accum):
            xb, yb = ds.batch(a.micro, a.seq, rng)
            x = torch.from_numpy(xb).cuda(local, non_blocking=True)
            y = torch.from_numpy(yb).cuda(local, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            (loss / a.accum).backward()"""

new = """        for _mi in range(a.accum):
            xb, yb = ds.batch(a.micro, a.seq, rng)
            x = torch.from_numpy(xb).cuda(local, non_blocking=True)
            y = torch.from_numpy(yb).cuda(local, non_blocking=True)
            #: 前 accum-1 个 micro-batch 不做 all-reduce（SYS 链路 12.1 GB/s，同步很贵）
            _ctx = ddp.no_sync() if _mi < a.accum - 1 else torch.enable_grad()
            with _ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = ddp(x)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                (loss / a.accum).backward()"""

if old in s:
    s = s.replace(old, new, 1)
    print("✅ 已加 no_sync")
else:
    print("⚠️ 未匹配到累积循环")

#: 同时加一个 --no-sync-off 开关，方便 A/B 对比
old2 = '    ap.add_argument("--decay-lr", type=float, default=0.2, help="decay 起点 LR 系数")'
new2 = ('    ap.add_argument("--decay-lr", type=float, default=0.2, help="decay 起点 LR 系数")\n'
        '    #: 关掉 no_sync（用于 A/B 对比通信占比；默认开启）\n'
        '    ap.add_argument("--no-sync-off", action="store_true")')
if old2 in s:
    s = s.replace(old2, new2, 1)
    print("✅ 已加 --no-sync-off")
else:
    print("⚠️ 未匹配参数锚点")

if "--no-sync-off" in s:
    s = s.replace('_ctx = ddp.no_sync() if _mi < a.accum - 1 else torch.enable_grad()',
                  '_ctx = (ddp.no_sync() if (_mi < a.accum - 1 and not a.no_sync_off)\n'
                  '                    else torch.enable_grad())', 1)

P.write_text(s, encoding="utf-8")
ast.parse(s)
print(f"语法 OK · {len(s):,} 字节")
