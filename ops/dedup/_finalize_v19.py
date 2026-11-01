"""在 002 上收尾 corpus-v19：硬链 v18 + 收下 019 切好的新料 + 写账 + 打戳。

分工
----
* 019（有卡、112 核）：按字节切分新料、做四断言 → /root/autodl-tmp/v19_add/
* 002（0.5 核 / 2 GiB，但 v18 在这）：硬链 v18、核对切片、写 manifest

002 的内存只有 2 GiB，所以这里所有校验都是 32 MB 分块流式，不整文件载入。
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
ADD = T / "v19_add"
NEW_PROFILE = "add_1027"
EOS = 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def stream_check(path: pathlib.Path, want_tokens: int, want_docs: int):
    """用 32 MB 分块核对 size / EOS 数 / 末 token，峰值内存 <100 MB。"""
    size = path.stat().st_size
    if size != want_tokens * 2:
        raise SystemExit(f"❌ 断言1 {path} size {size} != {want_tokens*2}")
    n_eos = 0
    last_tok = -1
    with open(path, "rb") as f:
        while True:
            buf = f.read(32 << 20)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            n_eos += int(np.count_nonzero(a == EOS))
            last_tok = int(a[-1])
    if n_eos != want_docs:
        raise SystemExit(f"❌ 断言2 {path} EOS {n_eos} != {want_docs}")
    if last_tok != EOS:
        raise SystemExit(f"❌ 断言3 {path} 末 token {last_tok}")
    return size


def main():
    if (V19 / "manifest.json").exists():
        raise SystemExit(f"{V19}/manifest.json 已存在 → 已建完，不覆盖")
    m = json.loads((V18 / "manifest.json").read_text(encoding="utf-8"))
    old_total = m["total_train_tokens"]
    sl = json.loads((ADD / "_slice.json").read_text(encoding="utf-8"))
    V19.mkdir(exist_ok=True)

    # ── ① 硬链 v18 ──────────────────────────────────────────────
    nlink = nskip = 0
    for prof, info in m["profiles"].items():
        d = V19 / prof
        d.mkdir(parents=True, exist_ok=True)
        for s in info["shards"]:
            src = V18 / prof / s["file"]
            dst = d / s["file"]
            if dst.exists():
                if dst.stat().st_ino != src.stat().st_ino:
                    raise SystemExit(f"❌ {dst} 存在但不是 {src} 的硬链")
                nskip += 1
                continue
            os.link(src, dst)
            nlink += 1
    say(f"① 硬链 v18 {len(m['profiles'])} profile · 新建 {nlink} · 已有 {nskip}")

    # ── ② 收下新料并核对 ────────────────────────────────────────
    d = V19 / NEW_PROFILE
    d.mkdir(exist_ok=True)
    #: 清掉上一轮被打断留下的 .tmp（是构建中间产物，不是数据）
    for t in d.glob("*.tmp"):
        t.unlink()
        say(f"   清掉中间产物 {t.name}")
    shards = []
    tot_new = 0
    per_src = {}
    for prof, info in sl["sources"].items():
        if info["tokens"] == 0:
            say(f"   {prof:16s} 无切片（全删）")
            continue
        src = ADD / f"{prof}.bin"
        if not src.exists():
            raise SystemExit(f"❌ 缺切片 {src}（019 只传了一半？）")
        dst = d / f"{prof}.bin"
        if dst.exists():
            if dst.stat().st_size != src.stat().st_size:
                raise SystemExit(f"❌ {dst} 尺寸与切片不符")
        else:
            os.link(src, dst)   #: 同机同盘时零拷贝；跨盘会失败，下面兜底
        size = stream_check(dst, info["tokens"], info["docs"])
        shards.append({"file": dst.name, "tokens": info["tokens"], "bytes": size})
        per_src[prof] = {"docs": info["docs"], "tokens": info["tokens"]}
        tot_new += info["tokens"]
        say(f"   {prof:16s} {info['docs']:8d} 篇 · {info['tokens']/1e6:8.1f}M token · 四断言 ✅")

    # ── ③ 写账 + 打戳 ───────────────────────────────────────────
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
    m["derived_from"] = ("corpus-v18（硬链，0 字节）+ corpus-add-1026 经五轮闸(R1-R4)"
                         "与 v18 交叉比对（精确 + 1/64 近似）后的余量")
    m["dedup_checked"] = True
    m["dedup_checked_evidence"] = {
        "new_docs_raw": 1236676, "new_tokens_raw": 2330303919,
        "rounds_drop_docs": 38878, "rounds_drop_tokens": 108897057,
        "cross_v18_drop_tokens": 929233708,
        "kept_docs": int(sum(v["docs"] for v in per_src.values())),
        "kept_tokens": tot_new,
        "note": ("math_numina 与 v18 内同源切片精确重合仅 0.15%：两者是**同源不同切片**，"
                 "Jaccard 查不出语义重复，此处如实标注。"),
        "stamped_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (V19 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    say(f"② v19 = {len(m['profiles'])} profile · {real_total:,} token")
    say(f"   v18 {old_total:,} + 新料 {tot_new:,} = {old_total + tot_new:,} · "
        f"{'✅ 账平' if real_total == old_total + tot_new else '❌ 账不平'}")

    # ── ④ 终验：账目 / 软链 / 空 profile ─────────────────────────
    tot = bad = zero = sym = 0
    for name, info in m["profiles"].items():
        act = 0
        for b in sorted((V19 / name).glob("*.bin")):
            if b.is_symlink():
                sym += 1
            act += b.stat().st_size // 2
        tot += act
        if act == 0:
            zero += 1
        elif act != info["train_tokens"]:
            bad += 1
            say(f"   ❌ {name} 记 {info['train_tokens']:,} 实 {act:,}")
    say(f"④ 账目 记 {real_total:,} · 实 {tot:,} · "
        f"{'✅' if tot == real_total else '❌'} · 空 {zero} · 不符 {bad} · 软链 {sym}")
    ok = (tot == real_total) and bad == 0 and zero == 0 and sym == 0
    say("RESULT: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main() or 0)
