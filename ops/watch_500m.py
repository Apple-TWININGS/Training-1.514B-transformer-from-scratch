# -*- coding: utf-8 -*-
"""500M 巡检：只看、不碰。给两条腿（`M500` / `M500L`）做心跳与异常判定。

为什么要它：两条腿分别还要跑 **78 h / 52 h**（各 10B token，现在 22% / 30%），
而 `research/pretrain500.py` 的存盘是**原地覆盖** `*.latest.pt`（1.0–1.2 GB，
tmp+rename 都没有），一次写坏就只剩 `best.pt`。所以这套巡检看四件事：

    1. 心跳      最近的 metric 行有多新（超过 25 分钟没动 = 可疑）
    2. loss      NaN / inf / 比最近 100 行中位数高 1.6 倍（掉进不稳定的典型形状）
    3. 存盘      `*.latest.pt` 的 mtime 是否明显落后于 step（落后 = 写不动/卡在 IO）
    4. 磁盘      剩余 < 5 GB 会直接打断下一次存盘

用法：
    python ops/watch_500m.py                    # 打印 + 更新巡检文档
    python ops/watch_500m.py --json             # 只输出机器可读的一行 JSON
    python ops/watch_500m.py --alert-on-fail    # 有告警时退出码 2（给定时任务用）

⚠️ 它**不写盒子**、不重启、不 kill —— 唯一副作用是本地两个文件：
`ops/_500m_watch.jsonl`（历史）与 `docs/gpu-training/500m-巡检.md`（给人看）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_JSONL = HERE / "_500m_watch.jsonl"
DOC = ROOT / "docs" / "gpu-training" / "500m-巡检.md"
REMOTE = "/root/autodl-tmp/pretrain500"
TAGS = ("M500", "M500L")
ENV = str(ROOT.parent / "_dsh_gpu" / "gpu.env.nma1b")   #: `ssh_run.py` 按 cwd 解析这个名字 ⇒ 给绝对路径
SSH = ROOT.parent / "_dsh_gpu" / "ssh_run.py"   #: `_dsh_gpu` 在仓库**外面**（同级的另一个目录）
PY = sys.executable
STALE_MIN = 25.0
SPIKE_RATIO = 1.6
MIN_FREE_GB = 5.0
#: 500 步一次存盘；按观测 0.8 分钟 / 20 步 ⇒ 一次存盘约 20 分钟。给 2.5 倍余量。
CKPT_STALE_MIN = 50.0


def ssh(script: str, timeout: int = 90) -> str:
    script = script.replace("\r\n", "\n")
    tmp = HERE / "_watch_tmp.sh"
    tmp.write_text(script, encoding="utf-8")
    out = subprocess.run([PY, str(SSH), "--env", ENV, "-f", str(tmp)],
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"ssh 失败 rc={out.returncode}: {(out.stderr or out.stdout)[-300:]}")
    #: `ssh_run.py` 会在末尾补一行 `[exit code: N]`（给人看的状态标记），解析前要去掉，
    #: 否则 `df`/`stat` 的最后一行会变成它，数值解析直接崩。
    return "\n".join(x for x in out.stdout.splitlines() if not x.startswith("[exit code:"))


def probe() -> dict:
    """每条腿单独一次 SSH —— 一次拉两条时 `M500L` 的块偶尔解析不到，
    分开取虽然多花 2 秒，但**不会静默丢一条腿的心跳**（静默漏比慢糟）。"""
    out: dict[str, object] = {"arms": {}, "free_gb": None}
    for t in TAGS:
        script = "\n".join([
            "set -u",
            f"cd {REMOTE}",
            f"fin={t}.jsonl; lat={t}.latest.pt; bst={t}.best.json",
            'echo "@@J"',
            '{ tail -n 120 "$fin" 2>/dev/null || true; }',
            'echo "@@C"',
            "stat -c '%Y %s' \"$lat\" 2>/dev/null || echo '0 0'",
            'echo "@@B"',
            'cat "$bst" 2>/dev/null || echo "{}"',
        ]) + "\n"
        raw = ssh(script)
        out["arms"][t] = parse_arm(raw)
    df_script = "df -BG /root/autodl-tmp 2>/dev/null | tail -1\n"
    try:
        for line in ssh(df_script).splitlines():
            cells = line.split()
            if len(cells) >= 4 and cells[3].endswith("G"):
                out["free_gb"] = float(cells[3].rstrip("G"))
                break
    except (RuntimeError, ValueError):
        out["free_gb"] = None
    return out


def parse_arm(raw: str) -> dict:
    rec: dict[str, object] = {}
    part: dict[str, list[str]] = {"J": [], "C": [], "B": []}
    cur = "J"
    for line in raw.splitlines():
        if line.startswith("@@"):
            cur = line[2:].strip()[:1] or "J"
            continue
        part.setdefault(cur, []).append(line)
    recs = []
    for x in part["J"]:
        if not x.startswith("{"):
            continue
        try:
            recs.append(json.loads(x))
        except json.JSONDecodeError:
            pass
    rec["n_lines"] = len(recs)
    if recs:
        last = recs[-1]
        losses = [float(r["loss"]) for r in recs if isinstance(r.get("loss"), (int, float))]
        rec.update({
            "step": last.get("step"), "of": last.get("of"),
            "pct": last.get("pct"), "eta_h": last.get("eta_h"),
            "loss": last.get("loss"), "tok_per_s": last.get("tok_per_s"),
            "grad_norm": last.get("grad_norm"), "clip": last.get("clip"),
            "peak_gb": last.get("peak_gb"),
            "loss_median": round(statistics.median(losses), 4) if losses else None,
        })
    ck = [x for x in part["C"] if x.strip()]
    if ck:
        p = ck[0].split()
        rec["ckpt_mtime"] = int(p[0]) if p else 0
        rec["ckpt_mb"] = round(int(p[1]) / 1e6, 1) if len(p) > 1 else 0
    for x in part["B"]:
        if x.strip().startswith("{"):
            try:
                b = json.loads(x)
                rec["best_val_mean"] = b.get("val_mean")
                rec["best_step"] = b.get("step")
            except json.JSONDecodeError:
                pass
    return rec


def judge(snap: dict, now: int) -> list[str]:
    """返回告警列表；空列表 = 一切正常。"""
    alerts: list[str] = []
    for t, r in snap["arms"].items():
        if not r.get("n_lines"):
            alerts.append(f"{t}: metric 日志没有可解析的行（可能被打断）")
            continue
        age = (now - r.get("ckpt_mtime", 0)) / 60 if r.get("ckpt_mtime") else None
        if age is not None and age > CKPT_STALE_MIN:
            alerts.append(f"{t}: 最新存盘已 {age:.0f} 分钟没更新（阈值 {CKPT_STALE_MIN:.0f}）")
        loss = r.get("loss")
        med = r.get("loss_median")
        if isinstance(loss, float):
            if loss != loss or loss in (float("inf"), float("-inf")):
                alerts.append(f"{t}: loss 是 {loss}")
            elif med and loss > med * SPIKE_RATIO:
                alerts.append(f"{t}: loss {loss} 比中位数 {med} 高 {loss / med:.2f}×")
    if snap.get("free_gb") is not None and snap["free_gb"] < MIN_FREE_GB:
        alerts.append(f"磁盘只剩 {snap['free_gb']:.0f} GB（< {MIN_FREE_GB:.0f}）")
    return alerts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--alert-on-fail", action="store_true")
    a = ap.parse_args()

    snap = probe()
    now = int(time.time())
    alerts = judge(snap, now)

    #: 心跳靠**本地历史**判断：远程 mtime 只说明"文件在多近被写过"，
    #: 而"step 有没有往前走"必须两次采样比 —— 两个都要看，才分得清
    #: 「在跑但存盘慢」和「真的停了」。
    hist = []
    if OUT_JSONL.is_file():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines()[-50:]:
            try:
                hist.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    for t, r in snap["arms"].items():
        prev = None
        for h in reversed(hist):
            if h.get("arm") == t and h.get("step") is not None:
                prev = h
                break
        if prev and r.get("step") is not None and r["step"] <= prev["step"]:
            mins = (now - prev["t"]) / 60
            if mins >= STALE_MIN:
                alerts.append(f"{t}: step 卡在 {r['step']} 已 {mins:.0f} 分钟没动")
        with OUT_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": now, "arm": t, "step": r.get("step"),
                                "loss": r.get("loss"), "pct": r.get("pct"),
                                "ckpt_mb": r.get("ckpt_mb")}, ensure_ascii=False) + "\n")

    if a.json:
        print(json.dumps({"snap": snap, "alerts": alerts}, ensure_ascii=False))
    else:
        print(f"巡检时间 {time.strftime('%Y-%m-%d %H:%M:%S')} · 磁盘剩余 {snap.get('free_gb')} GB")
        for t, r in snap["arms"].items():
            age = (now - r.get("ckpt_mtime", 0)) / 60 if r.get("ckpt_mtime") else float("nan")
            print(f"  {t:6s} step {r.get('step')}/{r.get('of')} ({r.get('pct')}%) · "
                  f"loss {r.get('loss')} (中位 {r.get('loss_median')}) · "
                  f"{r.get('tok_per_s')} tok/s · eta {r.get('eta_h')} h · "
                  f"best {r.get('best_val_mean')}@{r.get('best_step')} · 存盘 {r.get('ckpt_mb')} MB {age:.0f} 分钟前")
        print("  ✓ 一切正常" if not alerts else "  ⚠ " + "\n  ⚠ ".join(alerts))

    write_doc(snap, alerts, now)
    return 2 if (alerts and a.alert_on_fail) else 0


def write_doc(snap: dict, alerts: list[str], now: int) -> None:
    L = ["# 500M 巡检（自动生成）", "",
         f"> 生成：`python ops/watch_500m.py` · {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))}"
         f" · 远端 `{REMOTE}` · 磁盘剩余 {snap.get('free_gb')} GB", "",
         "| 腿 | 步 / 总步 | 进度 | loss（近 120 行中位） | tok/s | ETA | best val_mean | 最新存盘 |",
         "|---|---|---|---|---|---|---|---|"]
    for t, r in snap["arms"].items():
        age = (now - r.get("ckpt_mtime", 0)) / 60 if r.get("ckpt_mtime") else float("nan")
        L.append(f"| `{t}` | {r.get('step')} / {r.get('of')} | {r.get('pct')}% | "
                 f"{r.get('loss')}（{r.get('loss_median')}） | {r.get('tok_per_s')} | "
                 f"{r.get('eta_h')} h | {r.get('best_val_mean')} @ {r.get('best_step')} | "
                 f"{r.get('ckpt_mb')} MB · {age:.0f} 分钟前 |")
    L += ["", "## 判定", ""]
    L += [f"- ⚠ {x}" for x in alerts] if alerts else ["- ✓ 心跳、loss、存盘、磁盘四项都正常"]
    L += ["", "## 这套巡检看什么（四项，都只看不碰）", "",
          "1. **心跳**：最新存盘 mtime + step 有没有往前走（两次采样比）—— 分得清「在跑但存盘慢」与「真停了」。",
          "2. **loss**：NaN / inf / 比近 120 行中位数高 1.6 倍。",
          "3. **存盘**：`*.latest.pt` 超过 50 分钟没更新 ⇒ 可疑（正常约 20 分钟一次）。",
          "4. **磁盘**：剩余 < 5 GB 会直接打断下一次存盘。", "",
          "⚠️ 已知风险（**不加轮转就是这个形状**）：`research/pretrain500.py` 存 `*.latest.pt` 是**原地覆盖**，"
          "没有 tmp+rename ⇒ 写一半崩掉会把唯一的最新权重弄坏。抢救办法是 `ops/_backup_ckpt.py` "
          "定期把 latest 快照到本地 `E:\\模型权重备份\\500M\\`（和本页配套用）。"]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
