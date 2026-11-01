# -*- coding: utf-8 -*-
"""一轮 SFT 的**端到端驱动**：远端训练 → 远端评测 → **自动把权重拉回本地** → 记账。

为什么需要它：用户下午就要求"训练完直接拉回来"，但那八个 `N336S*` 轮次跑完后
一份都没拉回本地（`pull_ckpt.py` 写了却没接到任何脚本里），结果一误删就真没了。
这个脚本把"训练→评测→拉权重"绑成一条，**不再依赖人记得手动拉**。

用法：
    python ops/round_runner.py --tag N336S8 --init N336S.pt --mix n336_s8.json \
        --steps 800 --lr 8e-6 [--dry-run]
    python ops/round_runner.py --tag N336S2 --init N336S.pt --mix n336_s2.json --steps 1200 --lr 1e-5

产物：
    checkpoints/n336/<TAG>.pt        （自动拉回，含 _MANIFEST.json）
    docs/bench/<tag 小写>/final_*.jsonl、bench_*.jsonl（自动拉回）
    docs/SFT轮次台账.md（追加一行）
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

R = pathlib.Path(__file__).resolve().parent.parent
SSH = pathlib.Path(r"D:\my_projects\_dsh_gpu\ssh_run.py")
#: ⚠️ `ssh_run.py --env gpu.env.xxx` 是按**当前工作目录**找 env 文件的；
#: 从仓库根目录调用必须把 cwd 切到 `_dsh_gpu`，否则 0.0 分钟就返回 1（第一版就栽在这）。
SSH_CWD = pathlib.Path(r"D:\my_projects\_dsh_gpu")
ENV = "gpu.env.oldbox"
REMOTE_RF = "/root/autodl-tmp/rf"
LEDGER = R / "docs" / "SFT轮次台账.md"


def sh(args: list[str], check: bool = False, cwd: pathlib.Path | None = None) -> int:
    p = subprocess.run(args, cwd=str(cwd or R))
    if check and p.returncode != 0:
        raise SystemExit(f"✗ 失败：{' '.join(args[:3])}…")
    return p.returncode


def remote(script: str, check: bool = False) -> int:
    """把一段 shell 写到临时文件再执行（ssh_run -f），避免引号/展开踩坑。"""
    tmp = pathlib.Path(r"D:\my_projects\_dsh_gpu\_round_cmd.sh")
    tmp.write_text(script, encoding="utf-8")
    return sh([sys.executable, str(SSH), "--env", ENV, "-f", str(tmp)],
              check=check, cwd=SSH_CWD)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--init", required=True, help="远端 n336/ 下的起点权重文件名")
    ap.add_argument("--mix", required=True, help="远端 _lesson9/ 下的混料文件名")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", default="8e-6")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    out = f"/root/autodl-tmp/n336/{a.tag}.pt"
    plan = f"""
set +e
cd {REMOTE_RF}
echo "=== SFT {a.tag} ==="
/root/miniconda3/bin/python -u -m research.sft_modern --init /root/autodl-tmp/n336/{a.init} \
  --sft /root/autodl-tmp/_lesson9/{a.mix} --out {out} \
  --steps {a.steps} --batch 8 --seq 512 --lr {a.lr} --log-every 200 2>&1 | tail -2
echo "=== 评测（期末/期中）==="
/root/miniconda3/bin/python ops/_bench_pt_run.py --ckpt {out} --bench docs/bench/bench_final.json \
  --out /root/autodl-tmp/_lesson9/final_{a.tag}.jsonl --device cuda 2>&1 | tail -1
/root/miniconda3/bin/python ops/_bench_pt_run.py --ckpt {out} --bench docs/bench/bench200.json \
  --out /root/autodl-tmp/_lesson9/bench_{a.tag}.jsonl --device cuda 2>&1 | tail -1
ls -lh {out}
"""
    print(plan if a.dry_run else f"开始 {a.tag}：{a.steps} 步 · lr {a.lr} · init {a.init}")
    if a.dry_run:
        return 0

    t0 = time.time()
    rc = remote(plan)
    print(f"远端返回码 {rc}（0=成功）· {(time.time()-t0)/60:.1f} 分钟")

    # ---- ① 拉权重（这一步就是用户要的"训练完自动拉"）
    dst = R / "checkpoints" / "n336"
    dst.mkdir(parents=True, exist_ok=True)
    print(f"→ 自动拉权重到 {dst}/{a.tag}.pt")
    sh([sys.executable, str(R / "ops" / "par_download.py"), "--env", ENV,
        "--remote", out, "--local", str(dst / f"{a.tag}.pt"), "--streams", "8"], check=True)

    # ---- ② 拉评测结果
    lower = a.tag.lower()
    (R / "docs" / "bench" / lower).mkdir(parents=True, exist_ok=True)
    for fname in (f"final_{a.tag}.jsonl", f"bench_{a.tag}.jsonl"):
        sh([sys.executable, str(SSH), "--env", ENV, "get",
            f"/root/autodl-tmp/_lesson9/{fname}", str(R / "docs" / "bench" / lower / fname)],
           cwd=SSH_CWD)

    # ---- ③ 记账
    if not LEDGER.is_file():
        LEDGER.write_text("# SFT 轮次台账\n\n| 时间 | 轮次 | 步数 | lr | 权重 | 本地备份 |\n|---|---|---:|---|---|---|\n",
                          encoding="utf-8")
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(f"| {time.strftime('%F %H:%M')} | {a.tag} | {a.steps} | {a.lr} | "
                f"{out} | checkpoints/n336/{a.tag}.pt ✓ |\n")
    print(f"✓ {a.tag} 完成：权重已落本地，台账已记")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
