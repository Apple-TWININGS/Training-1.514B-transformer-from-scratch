# -*- coding: utf-8 -*-
"""在 002 上常驻：等训练跨过 82% / 85%，把 latest.pt 拷到 021（/root/autodl-tmp/ckpt1p5/base82p.pt、base85p.pt）。

- 只在**跨过阈值后第一次**拷贝（用标记文件防重复）
- 拷贝期间不打断训练（纯 scp，读盘）
"""
import json
import pathlib
import subprocess
import time

LOG = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/log.jsonl")
LATEST = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/latest.pt")
TOTAL = 183_105
TARGETS = [(0.82, "base82p"), (0.85, "base85p")]
KEY = "/root/_xv"
DEST = "root@connect.nma1.seetacloud.com"


def step_now() -> int:
    try:
        lines = LOG.read_text(encoding="utf-8", errors="ignore").splitlines()[-3:]
        for ln in reversed(lines):
            if ln.strip():
                return int(json.loads(ln)["step"])
    except Exception:
        pass
    return 0


done = set()
print("watcher 启动", flush=True)
while True:
    st = step_now()
    frac = st / TOTAL
    for thr, name in TARGETS:
        if frac >= thr and st > 0 and name not in done:
            dst = f"/root/autodl-tmp/ckpt1p5/{name}.pt"
            print(f"[{time.strftime('%F %T')}] step {st} = {frac:.2%} ≥ {thr:.0%}，开始拷 {name}", flush=True)
            rc = subprocess.call([
                "scp", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                "-P", "13597", "-i", KEY, str(LATEST), f"{DEST}:{dst}",
            ])
            print(f"[{time.strftime('%F %T')}] 拷贝 {name} rc={rc}", flush=True)
            done.add(name)
            pathlib.Path(f"/root/_{name}.pulled").write_text(str(st), encoding="utf-8")
    if len(done) == len(TARGETS):
        print("两个阈值都完成，退出", flush=True)
        break
    time.sleep(300)
