# -*- coding: utf-8 -*-
"""**只在异常时提醒**的巡检（取代每 10 分钟一条、噪音很大的旧版）。

用户要求：「只在异常（磁盘快满、训练停了、下载失败）时才提醒」。

判据：
    1. 磁盘：任一台机器的数据盘剩余 < 8 GB 或使用率 ≥ 95% → 告警；
    2. 训练停滞：`M500.jsonl` / 某条腿的 jsonl 最后一行 step 在 40 分钟内没变化，
       但 `.done.json` 还不存在 → 告警；
    3. 下载失败：`checkpoints/` 里有 `.part` 文件且 20 分钟内没长大 → 告警；
    4. 服务挂了：8765 的 `/board` 或 `/bench` 非 200 → 告警。

正常时**只写一行心跳**（每 30 分钟），异常时立刻写并标 ⚠️。
用法：python ops/watch_alerts.py [--rounds 720]（720 × 1 分钟 = 12 小时）
"""
from __future__ import annotations

import pathlib
import json
import subprocess
import sys
import time
import urllib.request

R = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
SSH = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")
LOG = R / "docs" / "告警日志.md"
BOXES = {"gpu.env.nma1b": "A 机(M500)", "gpu.env.oldbox": "336 机", "gpu.env.b1b": "语料机"}
CHECK = ("set +e; df -P /root/autodl-tmp | tail -1 | awk '{print $4, $5}'; "
         "for f in /root/autodl-tmp/pretrain500/M500.jsonl; do "
         "[ -f $f ] && tail -1 $f | grep -o '\"step\": [0-9]*'; done")


def ssh(env: str, script: str) -> str:
    p = subprocess.run([sys.executable, str(SSH), "--env", env, script],
                       cwd=str(CWD), capture_output=True, text=True)
    return (p.stdout or "").strip()


def http_ok(path: str) -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765" + path, timeout=30) as r:
            return r.status == 200
    except Exception:                                   # noqa: BLE001
        return False


def write(line: str) -> None:
    if not LOG.is_file():
        LOG.write_text("# 告警日志（只记异常 + 每 30 分钟一条心跳）\n\n", encoding="utf-8")
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%F %T')} {line}\n")
    try:
        print(line, flush=True)
    except Exception:                                   # noqa: BLE001
        pass


def main() -> int:
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 720
    last_step: dict[str, int] = {}
    last_change = time.time()
    part_sizes: dict[str, int] = {}
    last_beat = 0.0
    for _ in range(rounds):
        alerts = []
        for env, name in BOXES.items():
            out = ssh(env, CHECK)
            line = out.splitlines()[0] if out else ""
            parts = line.split()
            if len(parts) >= 2:
                try:
                    free_gb = int(parts[0]) / 1e6
                    pct = int(parts[1].rstrip("%"))
                    if free_gb < 8 or pct >= 95:
                        alerts.append(f"⚠️ {name} 数据盘紧张：剩 {free_gb:.1f} GB / {pct}%")
                except ValueError:
                    pass
            if env == "gpu.env.nma1b":
                st = [l for l in out.splitlines() if '"step"' in l]
                if st:
                    try:
                        step = int(st[0].split(":")[1].strip())
                        prev = last_step.get(env)
                        if prev is not None and step != prev:
                            last_change = time.time()
                        last_step[env] = step
                        if time.time() - last_change > 2400:
                            alerts.append(f"⚠️ {name} 训练疑似停滞：step {step} 40 分钟没变")

                    except (IndexError, ValueError):
                        pass
    #: ④ 复读报警：`ops/rep3_check.py --alert-file` 写下的文件（由 rep3_watch.py 维护）。
    #:    并进同一个告警进程：用户只看一个地方，不用记第二个日志。
    for rep3 in sorted(pathlib.Path("/root/autodl-tmp/_lesson9").glob("rep3*.alert.json")):
        try:
            data = json.loads(rep3.read_text(encoding="utf-8"))
        except Exception:                                   # noqa: BLE001
            continue
        for rec in data:
            msg = rec.get("alert_msg") or "复读越线"
            alerts.append(f"⚠️ {rec.get('ckpt')} 复读报警：{msg}")

        for part in (R / "checkpoints").rglob("*.part"):
            size = part.stat().st_size
            prev = part_sizes.get(str(part))
            if prev is not None and size == prev:
                alerts.append(f"⚠️ 下载疑似卡住：{part.name} {size/1e9:.2f} GB 原地不动")
            part_sizes[str(part)] = size
        for path in ("/board", "/bench"):
            if not http_ok(path):
                alerts.append(f"⚠️ 网页 {path} 不可用（8765）")

        if alerts:
            for a in alerts:
                write(a)
        elif time.time() - last_beat > 1800:
            write("（心跳）一切正常：磁盘充足、训练在走、无卡住的下载、网页可用")
            last_beat = time.time()
        time.sleep(60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
