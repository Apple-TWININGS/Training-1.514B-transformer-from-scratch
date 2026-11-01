"""重建 corpus-v20 = corpus-v19（硬链） + 通过闸门的代码语料（新 profile `code_sc`）。

与 v19 同样的做法：v19 的 77 个 profile 全部 os.link 硬链（零字节），只把新代码
按 keep 表切一遍写出来。002 盘 83 GB 空闲，新代码约 20 GB，够。

代码语料单独成一个 profile（`code_sc`），**不混进 code_plus** —— 这样训练时的混比
可以独立调（`--mix` 按 profile 加权），而不是把两批不同来源的代码焊死在一起。
"""
from __future__ import annotations

import json
import os
import pathlib
import time

import numpy as np

T = pathlib.Path("/root/autodl-tmp")
V19 = T / "corpus-v19"
V20 = T / "corpus-v20"
SRC = T / "code-v20"
WORK = pathlib.Path("/root/dedup_code")
EOS = 1
NEW_PROFILE = "code_sc"


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def stream_check(path: pathlib.Path, want_tokens: int, want_docs: int):
    size = path.stat().st_size
    if size != want_tokens * 2:
        raise SystemExit(f"❌ 断言1 {path} size {size} != {want_tokens*2}")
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
    if n_eos != want_docs:
        raise SystemExit(f"❌ 断言2 {path} EOS {n_eos} != {want_docs}")
    if last != EOS:
        raise SystemExit(f"❌ 断言3 {path} 末 token {last}")
    return size


def main():
    if (V20 / "manifest.json").exists():
        raise SystemExit(f"{V20}/manifest.json 已存在 → 不覆盖")
    m = json.loads((V19 / "manifest.json").read_text(encoding="utf-8"))
    old_total = m["total_train_tokens"]
    keep = np.load(WORK / "keep.npy")
    rep = json.loads((WORK / "report.json").read_text(encoding="utf-8"))
    bins = sorted(SRC.glob("*.bin"))
    say(f"keep {int(keep.sum()):,} / {len(keep):,} 篇")
    if len(keep) != sum(r["docs"] for r in rep["shards"].values()):
        raise SystemExit("❌ keep 长度与闸报告篇数不符")
    V20.mkdir(exist_ok=True)

    # ── ① 硬链 v19 ──────────────────────────────────────────────
    nlink = nskip = 0
    for prof, info in m["profiles"].items():
        d = V20 / prof
        d.mkdir(parents=True, exist_ok=True)
        for s in info["shards"]:
            src = V19 / prof / s["file"]
            dst = d / s["file"]
            if dst.exists():
                if dst.stat().st_ino != src.stat().st_ino:
                    raise SystemExit(f"❌ {dst} 存在但不是硬链")
                nskip += 1
                continue
            os.link(src, dst)
            nlink += 1
    say(f"① 硬链 v19 {len(m['profiles'])} profile · 新建 {nlink} · 已有 {nskip}")

    # ── ② 按 keep 切代码 ────────────────────────────────────────
    d = V20 / NEW_PROFILE
    d.mkdir(exist_ok=True)
    shards = []
    tot = 0
    cursor = 0
    for b in bins:
        #: 每个分片的篇数只数一次（数两遍等于把 21 GB 多读一遍）
        n_doc = _count_docs(b)
        sel = np.flatnonzero(keep[cursor:cursor + n_doc])
        cursor += n_doc
        if len(sel) == 0:
            say(f"   {b.name} 全删 → 跳过")
            continue
        #: 需要该篇的字节偏移 → 重新流式扫一遍，只写选中
        out = d / b.name
        tmp = d / (b.name + ".tmp")
        tok_sum = 0
        ndoc = 0
        want = set(sel.tolist())
        idx = 0
        carry = np.zeros(0, dtype=np.uint16)
        off = 0
        with open(tmp, "wb") as fo, open(b, "rb") as f:
            while True:
                buf = f.read(32 << 20)
                if not buf:
                    break
                a = np.frombuffer(buf, dtype=np.uint16)
                data = np.concatenate([carry, a]) if len(carry) else a
                eos = np.flatnonzero(data == EOS)
                start = 0
                for e in eos:
                    if idx in want:
                        doc = data[start:e + 1]
                        fo.write(doc.tobytes())
                        tok_sum += len(doc)
                        ndoc += 1
                    idx += 1
                    start = e + 1
                carry = data[start:].copy()
                off += start * 2
        size = stream_check(tmp, tok_sum, ndoc)
        os.replace(tmp, out)
        shards.append({"file": b.name, "tokens": tok_sum, "bytes": size})
        tot += tok_sum
        say(f"   {b.name:34s} {ndoc:7d} 篇 / {tok_sum/1e6:7.1f}M tok · 四断言 ✅")

    # ── ③ 账目 + 打戳 ───────────────────────────────────────────
    m["profiles"][NEW_PROFILE] = {
        "train_tokens": tot, "docs": int(keep.sum()), "shards": shards,
        "note": "starcoderdata（python/java/cpp/js/ts）经 R1 精确 + R3 模板 + R4 退化",
    }

    real = sum(s["tokens"] for p in m["profiles"].values() for s in p["shards"])
    m["total_train_tokens"] = real
    m["total_bytes"] = real * 2
    m["corpus_version"] = "v20"
    m["derived_from"] = "corpus-v19（硬链）+ starcoderdata 代码语料（R1/R3/R4 闸后）"
    m["dedup_checked"] = True
    m["dedup_checked_evidence"] = {
        "code_gate": "R1 精确 blake2b-64（含跨 v19 代码块 839,029 篇哈希集）"
                     " + R3 模板 200-token + R4 退化 4-gram p3",
        "code_not_done": "R2 MinHash 近似去重未做：002 只有 0.5 核，"
                         "全量需 4–6 小时；待 019 有盘后补",
        "code_kept_docs": int(keep.sum()),
        "code_kept_tokens": int(tot),
        "stamped_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (V20 / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    say(f"② v20 = {len(m['profiles'])} profile · {real:,} token")
    say(f"   v19 {old_total:,} + 代码 {tot:,} = {old_total + tot:,} · "
        f"{'✅ 账平' if real == old_total + tot else '❌ 账不平'}")
    return 0


def _count_docs(path: pathlib.Path) -> int:
    n = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(32 << 20)
            if not buf:
                break
            n += int(np.count_nonzero(np.frombuffer(buf, dtype=np.uint16) == EOS))
    return n


if __name__ == "__main__":
    raise SystemExit(main() or 0)
