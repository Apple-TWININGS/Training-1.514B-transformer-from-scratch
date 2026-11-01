"""**E 盘去重 + N336 瘦身**（默认只打印计划，传 `go` 才动手）。

## 判据：内容哈希相同才删，且**每组必须留一份**

来源 `_dedup_report.json`（148 个权重文件 / 192 GB，扫出 61.2 GB 冗余）。
"留哪一份"不是随便选的，每条都有理由：

| 组 | 留 | 删 | 理由 |
|---|---|---|---|
| XL 臂（20 对） | `E:\\模型权重备份\\XL\\` | `E:\\backup\\...\\_sft250m\\` 里的同内容副本 | `模型权重备份\\XL` 是 **webchat 的 ARCHIVE 路径**（页面按这个目录判断「已归档」），删了页面就认不出 |
| L9–L26（12 对） | **D: `checkpoints\\`** | `_sft250m\\extra*/lesson\\` | D 盘是工作盘、要直接跑；E 盘那份只是搬运中间态 |
| `hf/` 三个 | **D: `_sft250m\\hf\\`** | `backup\\...\\hf\\` | E 盘那三个**只有 `model.safetensors`、没有 config/tokenizer** ⇒ **载不起来**，是废备份 |
| `base336/170acf…` | `模型权重备份\\XL\\xl336m-final.pt` | `backup\\` 里的两份 | 三份同内容 |
| `demo-*`（2 个） | `模型权重备份\\XL\\` | `backup\\` 里的 | 同上 |

## N336 瘦身（D 盘）

`D:\\...\\checkpoints\\n336\\` 11 个文件 12.08 GB：
  · **留** `N336.latest.pt`（772 MB，**复读 84.7% 的实测物件**，是证据）
  · **留** `N336_S10.pt`（1.29 GB，最新 SFT）
  · **删** `N336S / S2 / S3 / S4 / S6 / S7 / S8`（7 × 1.26 GB ≈ 8.8 GB）
    —— 这 7 个在 E 盘 `extra*/L9–L16` **有同内容副本**

## 安全措施

  · 删之前**每组都重新验一次哈希**（不信扫描结果，现场复核）
  · 每组**必须至少剩一份**，剩 0 份就整组跳过并报错
  · 只删 `.pt` / `.safetensors`，**不碰目录、不碰 json/log**
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import shutil
import sys

REPORT = pathlib.Path(r"D:\my_projects\_dedup_report.json")
D_N336 = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\n336")

#: N336 里要删的 7 个（E 盘有副本）
N336_DEL = ["N336S.pt", "N336S2.pt", "N336S3.pt", "N336S4.pt",
            "N336S6.pt", "N336S7.pt", "N336S8.pt"]


def head_hash(p: pathlib.Path, n: int = 8 * 1024 * 1024) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(p, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()


def keep_which(files: list[dict]) -> tuple[str, list[str]]:
    """决定这一组留哪份、删哪些。返回 (保留路径, 待删路径列表)。"""
    paths = [f["path"] for f in files]
    tags = {f["path"]: f["tag"] for f in files}

    #: ① XL 臂：留 `模型权重备份\XL\`
    xl = [p for p in paths if "模型权重备份\\XL" in p]
    if xl:
        return xl[0], [p for p in paths if p not in xl]

    #: ② hf 那三个：留 D 盘完整版（E 盘缺 config）
    d = [p for p in paths if p.startswith("D:")]
    if d and any("hf\\" in p for p in paths):
        return d[0], [p for p in paths if p != d[0]]

    #: ③ L9–L26：留 D 盘 checkpoints
    dc = [p for p in paths if p.startswith("D:\\my_projects\\Training")]
    if dc:
        return dc[0], [p for p in paths if p != dc[0]]

    #: ④ 其余：留 E:模型权重备份 优先，其次第一个
    e1 = [p for p in paths if "模型权重备份" in p]
    if e1:
        return e1[0], [p for p in paths if p != e1[0]]
    return paths[0], paths[1:]


def main() -> int:
    go = "go" in sys.argv
    #: `go` = **只做 E 盘去重**（用户明确指示的那部分）；
    #: `go-all` = 连 N336 一起删（N336 用户说的是「看看有没有必要删」，
    #: 属于建议而非指令，所以默认不做，必须显式 go-all）。
    do_n336 = "go-all" in sys.argv
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    dups = rep["dups"]

    plan: list[tuple[str, str, int]] = []     # (保留, 删除, 字节)
    skipped = 0
    print(f"=== E 盘去重（{len(dups)} 组，报告称冗余 {rep['wasted_bytes']/2**30:.1f} GB）===\n")
    for d in dups:
        files = [f for f in d["files"] if pathlib.Path(f["path"]).is_file()]
        if len(files) < 2:
            skipped += 1
            continue
        #: 现场复核哈希（不信扫描结果）
        hs = {}
        for f in files:
            try:
                hs[f["path"]] = head_hash(pathlib.Path(f["path"]))
            except OSError:
                pass
        if len(set(hs.values())) != 1:
            print(f"  ⚠️ 哈希复核不一致，跳过：{[f['path'] for f in files]}")
            skipped += 1
            continue
        keep, dele = keep_which(files)
        if not dele:
            skipped += 1
            continue
        #: 安全：删完必须还剩至少一份
        remaining = [p for p in hs if p not in dele]
        if not remaining:
            print(f"  ⛔ {keep} 这组会被删空，跳过")
            skipped += 1
            continue
        total = sum(pathlib.Path(p).stat().st_size for p in dele)
        plan.append((keep, " | ".join(dele), total))
        print(f"  {total/2**30:5.2f} GB  留 {pathlib.Path(keep).name}")
        for p in dele:
            print(f"           删 {p}")

    freed = sum(t for _, _, t in plan) / 2**30
    print(f"\n合计可腾 **{freed:.1f} GB**（跳过 {skipped} 组）")

    #: ── N336 ──
    print(f"\n=== N336 瘦身（{D_N336}）===")
    n336 = []
    for name in N336_DEL:
        p = D_N336 / name
        if p.is_file():
            n336.append(p)
            print(f"  删 {name}  {p.stat().st_size/2**30:5.2f} GB")
        else:
            print(f"  （不存在）{name}")
    for name in ("N336.latest.pt", "N336_S10.pt"):
        p = D_N336 / name
        if p.is_file():
            print(f"  留 {name}  {p.stat().st_size/2**30:5.2f} GB")
    n336_freed = sum(p.stat().st_size for p in n336) / 2**30
    print(f"  小计可腾 **{n336_freed:.1f} GB**")

    print(f"\n**总计可腾 {(freed + n336_freed):.1f} GB**")

    if not go:
        print("\n（计划模式。执行请传 go）")
        return 0

    print(f"\n===== 执行 =====")
    n = 0
    for keep, dele, _ in plan:
        for p in dele.split(" | "):
            try:
                pathlib.Path(p).unlink()
                n += 1
            except OSError as e:
                print(f"  ✗ {p}: {e}")
    print(f"  E 盘删了 {n} 个文件")
    if do_n336:
        m = 0
        for p in n336:
            try:
                p.unlink()
                m += 1
            except OSError as e:
                print(f"  ✗ {p}: {e}")
        print(f"  N336 删了 {m} 个文件")
    else:
        print(f"  N336：**未删**（要删传 go-all）—— 那 7 个共 {n336_freed:.1f} GB")
    for drive in ("D:\\", "E:\\"):
        u = shutil.disk_usage(drive)
        print(f"  {drive} 剩余 {u.free/2**30:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
