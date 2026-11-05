# -*- coding: utf-8 -*-
"""归档一次性检查 —— **手动调用**。

容器内没有 cron（`crontab: command not found`），没有任何东西会自动跑它；
每来一次就检查一次当前 step，命中阈值并且目标文件还不存在时才归档。

用法：
    python /root/_archiver_once.py          # 检查 + 需要就归档
    python /root/_archiver_once.py --dry    # 只打印判定，不落盘、不写日志

幂等：目标文件已存在就跳过，训练期间可以反复调用。
阈值表见 FULL / LITE。

磁盘守卫（2026-11-06 加）：
    两个分支在落盘前都要先过一遍余量检查，不够就跳过并记日志，不写半截文件。
    要写的字节数按 latest.pt 反推 —— latest.pt = 模型 + Adam(m,v) ≈ 3 倍模型，
    所以 model-only ≈ latest.pt / 3，完整存档 ≈ latest.pt。
    再乘本文件的 *_HEADROOM 留出余量。
"""
import pathlib
import subprocess
import sys

CK = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2")
ARC = CK / "archive"
LOG = pathlib.Path("/root/_archiver.log")
PY = "/root/miniconda3/bin/python"

FULL = {25: 315348, 50: 630696, 75: 946045, 93: 1173096}
LITE = {62: 777483, 87: 1099678}

#: 落盘前要求的最低余量 = 本次要写的字节数 × 该倍数
FULL_HEADROOM = 2.0
LITE_HEADROOM = 2.0


def say(msg: str) -> None:
    """只打屏（dry / 无事发生时用，不污染日志）。"""
    print(msg, flush=True)


def log(msg: str) -> None:
    """打屏 + 追加日志。"""
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(msg + "\n")


def cur_step() -> int:
    p = CK / "log.jsonl"
    if not p.is_file():
        return 0
    try:
        last = p.read_text(encoding="utf-8").strip().splitlines()[-1]
    except Exception:
        return 0
    import json
    try:
        return int(json.loads(last).get("step", 0))
    except Exception:
        return 0


def free_bytes() -> int:
    import shutil
    return shutil.disk_usage("/root/autodl-tmp").free


def full_need(size: int) -> int:
    """完整存档要写的字节数（模型 + 优化器）。"""
    return int(size * FULL_HEADROOM)


def lite_need(size: int) -> int:
    """model-only 存档要写的字节数：latest.pt 的三分之一。"""
    return int(size / 3.0 * LITE_HEADROOM)


def has_room(need: int, free: int) -> bool:
    return free >= need


def main() -> int:
    dry = "--dry" in sys.argv
    ARC.mkdir(parents=True, exist_ok=True)

    step = cur_step()
    if step <= 0:
        say("step 读不到（log.jsonl 缺失或空），不动")
        return 0

    latest = CK / "latest.pt"
    if not latest.is_file() or latest.stat().st_size < 10_000_000_000:
        say(f"latest.pt 不可用（step={step}），不动")
        return 0

    size = latest.stat().st_size
    hit = False
    pending = sorted([(m, f"{p}% 完整") for p, m in FULL.items()]
                     + [(m, f"{p}% model-only") for p, m in LITE.items()])
    nxt = next(((m, t) for m, t in pending if step < m), None)

    #: 完整存档
    for pct, mark in FULL.items():
        tgt = ARC / f"step_{pct}pct_full.pt"
        if step < mark or tgt.exists():
            continue
        hit = True
        need, free = full_need(size), free_bytes()
        if not has_room(need, free):
            log(f"{pct}% 完整存档磁盘不足，跳过"
                f"（free={free/1e9:.0f}G need={need/1e9:.0f}G）")
            continue
        if dry:
            say(f"[dry] {pct}% 完整存档可做（free={free/1e9:.0f}G need={need/1e9:.0f}G）")
            continue
        log(f"step={step} >= {mark}（{pct}%）→ 完整存档")
        tmp = tgt.with_suffix(".tmp")
        try:
            import shutil
            shutil.copyfile(latest, tmp)
            tmp.replace(tgt)
            log(f"  OK {tgt.name} {tgt.stat().st_size/1e9:.2f} GB"
                f" · 余量 {free_bytes()/1e9:.0f}G")
        except Exception as exc:
            log(f"  ERR 完整存档失败 {type(exc).__name__}: {exc}")

    #: model-only 存档
    for pct, mark in LITE.items():
        tgt = ARC / f"step_{pct}pct_lite.pt"
        if step < mark or tgt.exists():
            continue
        hit = True
        need, free = lite_need(size), free_bytes()
        if not has_room(need, free):
            log(f"{pct}% model-only 磁盘不足，跳过"
                f"（free={free/1e9:.0f}G need={need/1e9:.0f}G）")
            continue
        if dry:
            say(f"[dry] {pct}% model-only 可做（free={free/1e9:.0f}G need={need/1e9:.0f}G）")
            continue
        log(f"step={step} >= {mark}（{pct}%）→ model-only")
        #: 默认保留 module./_orig_mod. 前缀（与 latest.pt 一致，评测脚本照旧能用）。
        #: 想产出对外发布用的干净键名版本，在下面参数里加 "--strip"。
        r = subprocess.run([PY, "/root/_extract_model.py", str(latest), str(tgt)],
                           capture_output=True, text=True)
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        log("  " + out[:400].replace("\n", "\n  "))
        if r.returncode != 0:
            log(f"  ERR returncode={r.returncode}，{tgt.name} 未生成，下次调用会重试")
        elif not tgt.exists():
            log(f"  ERR returncode=0 但 {tgt.name} 不存在")
        else:
            log(f"  · 余量 {free_bytes()/1e9:.0f}G")

    if not hit:
        if nxt:
            say(f"step={step} 未命中阈值；下一个 {nxt[1]} @ step {nxt[0]}"
                f"（还差 {nxt[0]-step:,} 步）")
        else:
            say(f"step={step}，全部存档点已处理完")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
