# -*- coding: utf-8 -*-
"""val PPL 趋势记录（CPU，官方口径 64×512=32,768 token，seed 20261111）。

用法：python ops/eval/val_ppl.py
输出：追加一行到 docs/audit/val_trend.jsonl，并打印 CE/PPL 与相对上一条的变化。
"""
from __future__ import annotations
import json, pathlib, re

import paramiko

HOST = "connect.nma1.seetacloud.com"
KEY = r"D:\from-laptop\.ssh\a800"
REMOTE_PATH = "/root/_val_trend.py"
REMOTE_CODE = r'''import sys, math, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "/root/repo")
from research.pretrain500 import GPT500
ck = "/root/autodl-tmp/ckpt_a3/latest.pt"
d = torch.load(ck, map_location="cpu", mmap=False, weights_only=False)
sd = {k.replace("module._orig_mod.", "").replace("module.", ""): v for k, v in d["model"].items()}
m = GPT500(vocab=65536, d=2304, n_layer=28, n_head=16, n_kv=4, hidden=5120,
           max_seq=4096, modern=True, tie=True)
m.load_state_dict(sd, strict=False); m.eval()
val = np.fromfile("/root/autodl-tmp/val/v21b/val.bin", dtype=np.uint16)
rng = np.random.RandomState(20261111)
SEQ, N = 512, 64
starts = rng.randint(0, val.size - SEQ - 1, size=N)
tot = 0.0
with torch.no_grad():
    for s in starts:
        x = torch.tensor(val[s:s+SEQ-1].astype(np.int64)).unsqueeze(0)
        y = torch.tensor(val[s+1:s+SEQ].astype(np.int64)).unsqueeze(0)
        tot += float(F.cross_entropy(m(x).reshape(-1, 65536), y.reshape(-1)))
ce = tot / N
print(f"VAL step={d.get('step')} ce={ce:.4f} ppl={math.exp(ce):.4f}")
'''


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=20639, username="root", key_filename=KEY, timeout=60,
              allow_agent=False, look_for_keys=False)
    sftp = c.open_sftp()
    with sftp.open(REMOTE_PATH, "w") as f:
        f.write(REMOTE_CODE)
    sftp.close()
    _i, o, e = c.exec_command(f"/root/miniconda3/bin/python {REMOTE_PATH} 2>&1 | tail -3", timeout=3600)
    text = (o.read() + e.read()).decode("utf-8", "ignore")
    c.close()
    m = re.search(r"VAL step=(\d+) ce=([\d.]+) ppl=([\d.]+)", text)
    if not m:
        print(text[-800:])
        return 1
    step, ce, ppl = int(m.group(1)), float(m.group(2)), float(m.group(3))
    path = pathlib.Path("docs/audit/val_trend.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = None
    if path.exists():
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        prev = rows[-1] if rows else None
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": step, "val_ce": ce, "val_ppl": ppl}, ensure_ascii=False) + "\n")
    msg = f"val step {step}: CE {ce:.4f} / PPL {ppl:.2f}"
    if prev:
        dce = (ce - prev["val_ce"]) / prev["val_ce"] * 100
        msg += f" · 较上次(step {prev['step']}) {dce:+.2f}%"
        if dce > 5:
            msg = "⚠ " + msg + "（超过 +5% 告警线）"
    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
