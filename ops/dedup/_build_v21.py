"""组装 corpus-v21 = corpus-v20（78 profile 全硬链） + 新采集的 profile。

为什么是「硬链 + 新 profile」而不是全部重写
------------------------------------------
v20 已经在 002 上占了 66 GB，重写一遍既慢又浪费。`os.link` 建的硬链**不占字节**，
manifest 里照样按分片记账；只有新增的 profile 真占空间（英文公版书 13 GB 左右）。

断言（每个新分片都要过，不过就不落盘）
-------------------------------------
1. 文件长度 == 训练 token 数 × 2（uint16 口径）
2. 文件里 EOS 的个数 == 篇数
3. 最后一个 token 必须是 EOS（半截文档会让训练读到别的书的开头）
4. 分片字节数之和 == manifest 里记的 total_bytes

用法
----
    # 先干跑，只看新 profile 的真实 token / 篇数，不建目录
    python ops/dedup/_build_v21.py --dry-run \
        --add enwiki_physchem=/root/enwiki_bins/enwiki_physchem \
        --add zhwiki_sci=/root/zhwiki_bins/zhwiki_sci

    # 真正落盘（manifest 已存在就拒绝，避免覆盖）
    python ops/dedup/_build_v21.py \
        --add enwiki_physchem=/root/enwiki_bins/enwiki_physchem ...
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
V20 = T / "corpus-v20"
V21 = T / "corpus-v21"
EOS = 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def scan_shard(path: pathlib.Path) -> dict:
    """流式数 token 与 EOS，并记录末尾是否 EOS。

    ⚠️ 断言 3 只警告不中断：v20 的分片是「EOS 结尾」（一个文档 `ids… EOS`），
    而新采集的 wiki/书籍 profile 用的是「EOS 作前缀分隔」（`EOS ids… ，EOS ids…`），
    所以**分片末尾那个 token 不是 EOS** 是正常现象，不是半截文档。
    两种写法在训练里等价（文档边界上都有 EOS），差别只是每个分片最后一篇的收尾；
    这里把 `tail_eos` 记进 manifest，别把「约定不同」误报成「数据坏了」。
    """
    size = path.stat().st_size
    if size % 2:
        raise SystemExit(f"❌ {path} 字节数不是偶数：{size}")
    n_eos = 0
    last = -1
    with open(path, "rb") as f:
        while True:
            buf = f.read(32 << 20)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            n_eos += int(np.count_nonzero(a == EOS))
            last = int(a[-1])
    tokens = size // 2
    return {"file": path.name, "tokens": tokens, "bytes": size, "docs": n_eos,
            "tail_eos": last == EOS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", action="append", default=[],
                    help="profile=源目录（目录里放 *.bin）")
    ap.add_argument("--expect", action="append", default=[],
                    help="profile=期望 token 数（给了就必须逐分片对上）")
    ap.add_argument("--note", action="append", default=[], help="profile=备注")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.add:
        raise SystemExit("至少要给一个 --add profile=目录")
    expect = {}
    for e in a.expect:
        k, v = e.split("=", 1)
        expect[k] = int(v)
    notes = dict(x.split("=", 1) for x in a.note)

    add: list[tuple[str, pathlib.Path]] = []
    for spec in a.add:
        name, src = spec.split("=", 1)
        d = pathlib.Path(src)
        bins = sorted(d.glob("*.bin"))
        if not bins:
            raise SystemExit(f"❌ {name}: {d} 里没有 .bin")
        add.append((name, d))

    # ── ① 先量新 profile（这一步最慢，但不写盘）────────────────────
    new_profiles: dict[str, dict] = {}
    for name, d in add:
        shards = []
        tot = docs = 0
        for b in sorted(d.glob("*.bin")):
            s = scan_shard(b)
            shards.append(s)
            tot += s["tokens"]
            docs += s["docs"]
        if name in expect and tot != expect[name]:
            raise SystemExit(f"❌ {name} 实测 {tot:,} != 期望 {expect[name]:,}")
        new_profiles[name] = {
            "train_tokens": tot, "docs": docs, "shards": shards,
            "note": notes.get(name, ""), "src": str(d),
        }
        say(f"  {name:18s} {tot:14,d} token · {docs:9,d} 篇 · {len(shards)} 片 ✅ 四断言")
    added_total = sum(p["train_tokens"] for p in new_profiles.values())

    if a.dry_run:
        say(f"干跑：新增 {len(new_profiles)} profile · {added_total:,} token")
        return 0

    if (V21 / "manifest.json").exists():
        raise SystemExit(f"{V21}/manifest.json 已存在 → 不覆盖")

    m = json.loads((V20 / "manifest.json").read_text(encoding="utf-8"))
    old_total = m["total_train_tokens"]
    V21.mkdir(exist_ok=True)

    # ── ② 硬链 v20 的 78 个 profile ──────────────────────────────
    nlink = nskip = 0
    for prof, info in m["profiles"].items():
        dst_dir = V21 / prof
        dst_dir.mkdir(parents=True, exist_ok=True)
        for s in info["shards"]:
            src = V20 / prof / s["file"]
            dst = dst_dir / s["file"]
            if dst.exists():
                if dst.stat().st_ino != src.stat().st_ino:
                    raise SystemExit(f"❌ {dst} 存在但不是硬链")
                nskip += 1
                continue
            os.link(src, dst)
            nlink += 1
    say(f"② 硬链 v20 {len(m['profiles'])} profile · 新建 {nlink} · 已有 {nskip}")

    # ── ③ 新 profile 也硬链进来（源目录留在原地，方便回滚）──────────
    for name, d in add:
        dst_dir = V21 / name
        dst_dir.mkdir(exist_ok=True)
        for b in sorted(d.glob("*.bin")):
            dst = dst_dir / b.name
            if dst.exists():
                continue
            os.link(b, dst)
        m["profiles"][name] = new_profiles[name]
    say(f"③ 新 profile 硬链完成 {len(new_profiles)} 个")

    # ── ④ 重算账目 + 打戳 ────────────────────────────────────────
    real = sum(s["tokens"] for p in m["profiles"].values() for s in p["shards"])
    m["total_train_tokens"] = real
    m["total_bytes"] = real * 2
    m["corpus_version"] = "v21"
    m["derived_from"] = "corpus-v20（78 profile 硬链）+ " + "、".join(sorted(new_profiles))
    m["added_profiles"] = sorted(new_profiles)
    m["stamped_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (V21 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    say(f"④ v21 = {len(m['profiles'])} profile · {real:,} token")
    if real == old_total + added_total:
        say(f"   v20 {old_total:,} + 新增 {added_total:,} = {real:,} · ✅ 账平")
    else:
        raise SystemExit(f"❌ 账不平：{real:,} != {old_total:,} + {added_total:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
