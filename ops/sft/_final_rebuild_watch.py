# -*- coding: utf-8 -*-
"""等 API 生成全部结束后，自动重建四个 SFT 版本并导出统计（2026-11-13）

触发条件：`pgrep -f _gen_api_batch.py` 连续两次为 0（避免刚好在换 worker 的瞬间误判）。
执行链：
  1. _build_ab_a.py  --apply      （A 版：v3 + 医疗 20k + API）
  2. _build_v5.py    --apply      （B 版：精选 75 万 + API）
  3. _finalize_versions.py --apply（小说去重/上限、通用版剔印尼、并入本地素材）
  4. _export_versions_stats.py    （tag 统计 → <HOME>/_sft_versions_stats.json）
  5. _export_domain_fast.py       （领域盘点 → <HOME>/_sft_domain_matrix.json）
完成后写 <HOME>/_sft_final_ready.txt（含四版条数与时间），供本地拉取。
"""
from __future__ import annotations

import pathlib
import subprocess
import time

PY = "<HOME>/miniconda3/bin/python"
REPO = "<HOME>/repo"
MARK = pathlib.Path("<HOME>/_sft_final_ready.txt")
WAIT_FILE = pathlib.Path("<HOME>/_sft_final_watch.log")


def gen_count() -> int:
    r = subprocess.run(["pgrep", "-fc", "_gen_api_batch.py"], capture_output=True, text=True)
    try:
        return int((r.stdout or "0").strip() or 0)
    except Exception:
        return 0


def log(msg: str) -> None:
    line = f"[{time.strftime('%F %T')}] {msg}"
    print(line, flush=True)
    with WAIT_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(script: str, *args: str) -> bool:
    log(f"▶ {script} {' '.join(args)}")
    r = subprocess.run([PY, "-u", f"ops/sft/{script}", *args], cwd=REPO,
                       capture_output=True, text=True)
    tail = (r.stdout or "")[-800:]
    err = (r.stderr or "")[-400:]
    log(f"  退出码 {r.returncode}\n{tail}")
    if r.returncode != 0 and err:
        log(f"  stderr: {err}")
    return r.returncode == 0


def main() -> None:
    log("watcher 启动，等待生成结束")
    zero_streak = 0
    while True:
        n = gen_count()
        if n == 0:
            zero_streak += 1
            log(f"生成进程 0（连续 {zero_streak}/2）")
            if zero_streak >= 2:
                break
        else:
            zero_streak = 0
        time.sleep(300)

    log("生成已全部结束，开始重建")
    ok = True
    ok &= run("_build_ab_a.py", "--apply")
    ok &= run("_build_v5.py", "--apply")
    ok &= run("_finalize_versions.py", "--apply")
    ok &= run("_export_versions_stats.py")
    ok &= run("_export_domain_fast.py")

    sizes = {}
    for p in ["sft_pro_A.json", "sft_general_A.json", "sft_pro_v5.json", "sft_general_v5.json"]:
        f = pathlib.Path("<CKPT_DIR>/sft") / p
        if f.is_file():
            sizes[p] = f"{f.stat().st_size / 1e9:.2f}GB"
    MARK.write_text(
        f"{time.strftime('%F %T')} · ok={ok}\n" + "\n".join(f"{k} {v}" for k, v in sizes.items()),
        encoding="utf-8")
    log(f"完成 ok={ok} → {MARK}")


if __name__ == "__main__":
    main()
