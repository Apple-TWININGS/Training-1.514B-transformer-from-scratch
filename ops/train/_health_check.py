#!/usr/bin/env python -u
# -*- coding: utf-8 -*-
"""每小时健康快照：写 _health.json（给会话读）+ _health.log（历史），异常时打 ALERT。

设计原则：只读轻量信息，不加载大文件、不碰 GPU 计算，跑一次 < 2 秒。
判定阈值来自 docs/巡检清单_20261106.md。
"""
import json
import pathlib
import shutil
import subprocess
import time

CK = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2")
LOGJ = CK / "log.jsonl"
def _latest_trainlog():
    cands = sorted(pathlib.Path("/root").glob("_train_v1416_r*.log"),
                   key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else pathlib.Path("/root/_train_v1416_r15.log")

TRAINLOG = _latest_trainlog()
REP_HB = pathlib.Path("/root/monitor/rep/.heartbeat")
ARC_HB = pathlib.Path("/root/_archiver_auto.heartbeat")
TREND = pathlib.Path("/root/monitor/rep/trend.csv")
OUT = pathlib.Path("/root/_health.json")
HIST = pathlib.Path("/root/_health.log")
ARCH = CK / "archive"
TOTAL = 183_105
MILESTONES = {"85%": 155639, "90%": 164795, "93%": 170288, "96%": 175781, "100%": 183105}
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def age_sec(p: pathlib.Path):
    try:
        return int(time.time() - p.stat().st_mtime)
    except Exception:
        return -1


def main():
    h = {"ts": time.strftime("%F %T"), "alerts": []}

    #: ── 训练日志末条 ──
    last = ""
    try:
        with LOGJ.open("rb") as f:
            f.seek(max(0, LOGJ.stat().st_size - 4096))
            last = f.read().decode("utf-8", "ignore").strip().splitlines()[-1]
        r = json.loads(last)
        h["step"] = int(r["step"])
        h["loss"] = round(float(r["loss"]), 4)
        h["tokens_b"] = round(r["tokens"] / 1e9, 3)
        h["bucket"] = r.get("bucket")
        h["profile"] = r.get("profile")
        h["gnorm"] = r.get("gnorm")
        h["progress"] = round(100 * h["step"] / TOTAL, 3)
    except Exception:
        h["alerts"].append("读不到 log.jsonl 末条")

    #: ── 吞吐 / 显存 / 温度（从训练日志尾巴抓）──
    tail = sh("tail -c 3000 %s" % TRAINLOG)
    import re
    m = re.findall(r"([\d,]+) tok/s", tail)
    if m:
        h["tok_s"] = int(m[-1].replace(",", ""))
        if h["tok_s"] < 16000:
            h["alerts"].append("tok/s 低于 16000：%d" % h["tok_s"])
    #: ── MFU（6ND 口径，2026-11-25 加）──
    #: MFU = 6·P·tok_s / (N_gpu · 峰值)。P=1,513,627,776；A800 PCie BF16 dense 峰值 312 TFLOPS。
    #: 注意：6ND 不含 attention 的二次项（seq 4096 时约 +11.6%）；含 attention 的真实 MFU 约高 3.6 个点。
    if h.get("tok_s"):
        h["mfu"] = round(6 * 1_513_627_776 * h["tok_s"] / (2 * 312e12) * 100, 1)

    m = re.findall(r"([\d.]+) GB/卡", tail)
    if m:
        h["gb_per_card"] = float(m[-1])
        if h["gb_per_card"] > 78:
            h["alerts"].append("> 78GB? ：%.1f GB" % h["gb_per_card"])

    #: ── GPU ──
    g = sh("nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw,"
           "temperature.gpu --format=csv,noheader,nounits")
    h["gpu"] = [x.strip() for x in g.splitlines() if x.strip()]
    for line in h["gpu"]:
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5:
            try:
                if float(p[4]) > 78:
                    h["alerts"].append("GPU%s 温度 %s°C" % (p[0], p[4]))
                if float(p[2]) < 50:
                    h["alerts"].append("GPU%s 利用率 %s%%" % (p[0], p[2]))
            except Exception:
                pass

    #: ── 磁盘 ──
    df = sh("df -BG /root/autodl-tmp | tail -1").split()
    if len(df) >= 4:
        h["disk_free_gb"] = int(df[3].rstrip("G"))
        if h["disk_free_gb"] < 40:
            h["alerts"].append("磁盘余量低：%d GB" % h["disk_free_gb"])

    #: ── 进程 ──
    h["n_train"] = int(sh("ps -eo args | grep '[_]train_1b_v2' | wc -l") or 0)
    h["n_watcher"] = int(sh("ps -eo args | grep '[_]watcher.py' | wc -l") or 0)
    h["n_repmon"] = int(sh("ps -eo args | grep '[_]rep_monitor.sh' | wc -l") or 0)
    h["n_archmon"] = int(sh("ps -eo args | grep '[_]archiver_auto.sh' | wc -l") or 0)
    if h["n_train"] < 2:
        h["alerts"].append("训练进程不足（%d）" % h["n_train"])
    for k, v in (("watcher", h["n_watcher"]), ("复读监控", h["n_repmon"]),
                 ("自动归档", h["n_archmon"])):
        if v < 1:
            h["alerts"].append("%s 不在（可能已退出）" % k)

    #: ── 心跳新鲜度 ──
    h["rep_hb_age_s"] = age_sec(REP_HB)
    if h["rep_hb_age_s"] > 1800:
        h["alerts"].append("复读监控心跳超 30 分钟")
    h["arc_hb_age_s"] = age_sec(ARC_HB)
    if h["arc_hb_age_s"] > 1800:
        h["alerts"].append("自动归档心跳超 30 分钟")

    #: ── 报错计数（只看最后一次「--- 重启」之后的行）──
    #: 2026-11-14：旧口径数全文件，重启失败的 4 条 RuntimeError 会永久挂账，
    #: 每小时都报一次「训练日志出现 4 处报错」，掩盖真正的新错误。
    h["errors"] = int(sh(
        "awk '/^--- 重启/{buf=\"\"} {buf=buf\"\\n\"$0} END{print buf}' %s "
        "| grep -cE 'CUDA out of memory|RuntimeError|NaN'" % TRAINLOG) or 0)
    if h["errors"] > 0:
        h["alerts"].append("本次重启后出现 %d 处报错" % h["errors"])

    #: ── 存档 ──
    try:
        h["archives"] = sorted(p.name for p in ARCH.glob("*") if p.is_file())
    except Exception:
        h["archives"] = []

    #: ── 复读趋势末行 ──
    try:
        rows = TREND.read_text(encoding="utf-8").strip().splitlines()
        if len(rows) > 1:
            head, last = rows[0].split(","), rows[-1].split(",")
            h["rep_last"] = dict(zip(head, last))
    except Exception:
        pass

    #: ── 下一个里程碑 ──
    nxt = None
    for name, st in sorted(MILESTONES.items(), key=lambda kv: kv[1]):
        if st > h.get("step", 0):
            nxt = {"name": name, "step": st,
                   "eta_h": round((st - h["step"]) / (h.get("tok_s", 20000) / 196_608) / 3600, 1)}
            break
    h["next"] = nxt

    OUT.write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding="utf-8")
    line = "[%s] step=%s (%.2f%%) loss=%s tok/s=%s mfu=%s%% disk=%sGB alerts=%d %s" % (
        h["ts"], h.get("step"), h.get("progress", 0), h.get("loss"), h.get("tok_s"),
        h.get("mfu"), h.get("disk_free_gb"), len(h["alerts"]),
        ("| " + "; ".join(h["alerts"])) if h["alerts"] else "")
    with HIST.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print("ALERT " + line if h["alerts"] else line)


if __name__ == "__main__":
    main()
