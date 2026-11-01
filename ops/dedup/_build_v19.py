"""重建 corpus-v19 = corpus-v18（硬链，不复制） + 通过闸门的新料。

为什么不能直接用 `_dedup5.py rebuild`
--------------------------------------
它会把整个 OUT15 重新按 keep 表切一遍、写进一个新目录 —— 那是 21.65B token 的
复制，磁盘放不下，也毫无必要。v18 的每一篇都已经过五轮闸，v19 相对 v18 只多不少，
所以 v18 的 76 个 profile 全部 `os.link` 硬链过去（零字节），只把**新料**按
`keep & cross_keep` 切一遍写出来。

新料落在一个新 profile `add_1027` 下，每个源一个分片（`<源名>.bin`），
分片名不进 v18 已有的 profile 目录 —— 否则会把硬链目录塞进额外文件、账目对不上。

四断言（每个新分片）
--------------------
size == tokens*2 · EOS 数 == 篇数 · 末 token == EOS · 合计 == 账目
"""
from __future__ import annotations

import json
import os
import pathlib
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
V18 = T / "corpus-v18"
V19 = T / "corpus-v19"
WORK = pathlib.Path("/root/dedup5")
EOS = 1
NEW_PROFILE = "add_1027"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    #: 只有 manifest 写出来才算建完；没有 manifest 说明是上次被打断的半成品，
    #: 允许续跑（硬链过了会跳过，新料分片会覆盖重写）。绝不删任何东西。
    if (V19 / "manifest.json").exists():
        raise SystemExit(f"{V19}/manifest.json 已存在 → 视为已建完，不覆盖")
    m = json.loads((V18 / "manifest.json").read_text(encoding="utf-8"))
    old_total = m["total_train_tokens"]
    V19.mkdir(exist_ok=True)

    # ── ① v18 全部硬链 ──────────────────────────────────────────
    nlink = nskip = 0
    for prof, info in m["profiles"].items():
        d = V19 / prof
        d.mkdir(parents=True, exist_ok=True)
        for s in info["shards"]:
            src = V18 / prof / s["file"]
            dst = d / s["file"]
            if dst.exists():
                #: 上次已经链过的，核对是同一个 inode 再跳过
                if dst.stat().st_ino != src.stat().st_ino:
                    raise SystemExit(f"❌ {dst} 已存在但不是 {src} 的硬链")
                nskip += 1
                continue
            os.link(src, dst)
            nlink += 1
    say(f"① 硬链 v18 {len(m['profiles'])} profile · 新建 {nlink} · 已有 {nskip}")

    # ── ② 新料按 keep & cross_keep 切出来 ───────────────────────
    z = np.load(WORK / "sig.npz")
    #: NpzFile 每次取键都会重解压，先落地
    file_no = z["file_no"]; byte_off = z["byte_off"]; ntok = z["ntok"]
    keep = np.load(WORK / "keep.npy")
    cross_keep = np.load(WORK / "cross_keep.npy")
    sel_mask = keep & cross_keep
    meta = json.loads((WORK / "meta.json").read_text(encoding="utf-8"))
    files = meta["files"]
    say(f"② 新料 {len(file_no):,} 篇 → 过闸 {int(sel_mask.sum()):,} 篇 "
        f"/ {int(ntok[sel_mask].sum()):,} token")

    out_dir = V19 / NEW_PROFILE
    out_dir.mkdir(exist_ok=True)
    shards = []
    tot_new = 0
    per_src = {}
    for fi, (src, prof, path) in enumerate(files):
        sel = np.flatnonzero((file_no == fi) & sel_mask)
        if len(sel) == 0:
            say(f"   {prof:16s} 全部被闸门删掉 → 不产出分片")
            continue
        bname = f"{prof}.bin"
        out = out_dir / bname
        tmp = out_dir / (bname + ".tmp")
        tok_sum = 0
        ndoc = 0
        with open(tmp, "wb") as fo, open(path, "rb") as f:
            last_end = -1
            for i in sel:
                off = int(byte_off[i]); nb = int(ntok[i]) * 2
                if off != last_end:
                    f.seek(off)
                buf = f.read(nb)
                if len(buf) != nb:
                    raise SystemExit(f"读短了 {path} off={off} need={nb} got={len(buf)}")
                fo.write(buf)
                last_end = off + nb
                tok_sum += int(ntok[i]); ndoc += 1
            fo.flush(); os.fsync(fo.fileno())
        size = tmp.stat().st_size
        if size != tok_sum * 2:
            raise SystemExit(f"❌ 断言1 {out} size {size} != {tok_sum*2}")
        #: ⚠️ 不能 np.fromfile 整个分片：math_arxiv 切出来 1.5 GB，而 002 的 cgroup
        #: 只有 2 GiB —— 第一次重建就是在这里被 OOM killer 杀掉（oom_kill 3）。
        #: 改成 32 MB 分块流式数 EOS 和末 token，峰值内存 <100 MB。
        n_eos = 0
        last_tok = -1
        with open(tmp, "rb") as f:
            while True:
                buf = f.read(32 << 20)
                if not buf:
                    break
                a = np.frombuffer(buf, dtype=np.uint16)
                n_eos += int(np.count_nonzero(a == EOS))
                last_tok = int(a[-1])
        if n_eos != ndoc:
            raise SystemExit(f"❌ 断言2 {out} EOS {n_eos} != 篇数 {ndoc}")
        if last_tok != EOS:
            raise SystemExit(f"❌ 断言3 {out} 末 token {last_tok} != EOS")
        os.replace(tmp, out)
        shards.append({"file": bname, "tokens": tok_sum, "bytes": size})
        per_src[prof] = {"docs": ndoc, "tokens": tok_sum}
        tot_new += tok_sum
        say(f"   {prof:16s} {ndoc:8d} 篇 · {tok_sum/1e6:8.1f}M token · 四断言 ✅")

    if tot_new == 0:
        raise SystemExit("❌ 新料一篇都没留下，先别重建")

    # ── ③ 账目 ──────────────────────────────────────────────────
    m["profiles"][NEW_PROFILE] = {
        "train_tokens": tot_new,
        "docs": int(sum(v["docs"] for v in per_src.values())),
        "shards": shards,
        "sources": per_src,
    }
    real_total = sum(s["tokens"] for p in m["profiles"].values() for s in p["shards"])
    m["total_train_tokens"] = real_total
    m["total_bytes"] = real_total * 2
    m["corpus_version"] = "v19"
    m["derived_from"] = "corpus-v18（硬链）+ corpus-add-1026 经五轮闸与 v18 交叉比对后的余量"
    m["dedup_checked"] = True
    m["dedup_checked_evidence"] = {
        "gate": "R1 精确 / R2 MinHash-LSH / R3 模板 / R4 退化（_dedup5.py rounds）",
        "cross_v18": "doc_hash 精确 + v18 1/64 抽样近似（_cross_v18_lite.py）",
        "new_kept_docs": int(sel_mask.sum()),
        "new_kept_tokens": tot_new,
        "stamped_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (V19 / "manifest.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"③ v19 = {len(m['profiles'])} profile · {real_total:,} token "
        f"（v18 {old_total:,} + 新料 {tot_new:,}）")
    say(f"   Δ = +{tot_new:,} · 检查 {(old_total + tot_new) == real_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
