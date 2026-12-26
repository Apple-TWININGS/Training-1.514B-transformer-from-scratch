"""按「先到先留」裁掉新 profile 之间的重复篇，产出 v21 的干净源目录。

为什么要裁
----------
`_xdedup_new.py` 实测：5 个新 profile 共 222,511 篇，**跨 profile 重复 22,251 篇
（10.00%）**——`zhwiki_histgeo` / `zhwiki_sci` / `zhwiki_civ` / `zhwiki_wenbo`
是同一份中文维基 dump 按不同关键词筛的，同一篇文章会同时命中多套关键词。
合进 v21 之前必须裁，否则等于给模型喂重复数据（复读的直接来源）。

保留顺序（先到先留）
--------------------
`sci` → `civ` → `wenbo` → `histgeo` → 英文的 `enwiki_physchem` 独立不冲突。

为什么让 `histgeo` 吃亏：它 147,065 篇 / 1.66 亿 token，是这批里最大的一份，
内容是维基的历史地理综述，边际价值最低；而 sci（物理化学）、civ（文博考古）、
wenbo（文物博物）恰好是 v20 的结构性缺口（化学 0、文博几乎没有）。
重复的那批文章留在哪个 profile 里对总 token 没影响，只影响混比时的标签。

用法
----
    python ops/dedup/_xdedup_trim.py --out <HOME>/v21_src \
        --profile zhwiki_sci=<HOME>/zhwiki_bins/zhwiki_sci ... --json <HOME>/xdedup_trim.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time

import numpy as np

EOS = 1


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def iter_docs(path: pathlib.Path):
    carry = np.zeros(0, dtype=np.uint16)
    with open(path, "rb") as f:
        while True:
            buf = f.read(32 << 20)
            if not buf:
                break
            a = np.frombuffer(buf, dtype=np.uint16)
            data = np.concatenate([carry, a]) if len(carry) else a
            eos = np.flatnonzero(data == EOS)
            if eos.size == 0:
                carry = data.copy()
                continue
            start = 0
            for e in eos:
                seg = data[start:e]
                if seg.size:
                    yield seg
                start = e + 1
            carry = data[start:].copy()
    if carry.size:
        yield carry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="append", required=True, help="名字=目录（按保留优先级给）")
    ap.add_argument("--out", default="<HOME>/v21_src")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out_root = pathlib.Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)

    # ── ① 先算 keep ──────────────────────────────────────────────
    seen: dict[bytes, str] = {}
    plan: list[tuple[str, pathlib.Path, list[np.ndarray]]] = []
    rep = {"profiles": {}, "stamped_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for spec in a.profile:
        name, src = spec.split("=", 1)
        d = pathlib.Path(src)
        masks = []
        n = keep = 0
        for b in sorted(d.glob("*.bin")):
            docs = list(iter_docs(b))
            mask = np.zeros(len(docs), dtype=bool)
            for i, doc in enumerate(docs):
                n += 1
                h = hashlib.blake2b(doc.tobytes(), digest_size=8).digest()
                if h in seen:
                    continue
                seen[h] = name
                mask[i] = True
                keep += 1
            masks.append(mask)
        plan.append((name, d, masks))
        rep["profiles"][name] = {"docs_in": n, "docs_keep": keep, "dropped": n - keep}
        say(f"  {name:18s} {n:9,d} 篇 → 留 {keep:9,d}（去 {n-keep:,}）")

    # ── ② 按 mask 重写 ──────────────────────────────────────────
    for name, d, masks in plan:
        dst = out_root / name
        dst.mkdir(parents=True, exist_ok=True)
        for old in dst.glob("*.bin"):
            old.unlink()
        tot = ndoc = 0
        for b, mask in zip(sorted(d.glob("*.bin")), masks):
            tmp = dst / (b.name + ".tmp")
            with open(tmp, "wb") as fo:
                parts: list[bytes] = []
                held = 0
                idx = 0
                for doc in iter_docs(b):
                    if mask[idx]:
                        parts.append(b"\x01\x00")
                        parts.append(doc.tobytes())
                        held += doc.size + 1
                        tot += doc.size + 1
                        ndoc += 1
                        #: 攒到 8M token（16MB）再写：逐篇 write 会让 14 万次小写把
                        #: 这活儿拖成几分钟；攒 bytes 比反复 np.concatenate 也快得多。
                        if held >= 8_000_000:
                            fo.write(b"".join(parts))
                            parts, held = [], 0
                    idx += 1
                if parts:
                    fo.write(b"".join(parts))
            tmp.replace(dst / b.name)
        rep["profiles"][name].update({"tokens": tot, "docs": ndoc})
        (dst / f"{name}_state.json").write_text(
            json.dumps({"profile": name, "docs": ndoc, "tokens": tot}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        say(f"  ✍ {name:18s} {ndoc:9,d} 篇 · {tot:14,d} token → {dst}")

    rep["total_tokens"] = sum(v.get("tokens", 0) for v in rep["profiles"].values())
    rep["total_docs"] = sum(v.get("docs", 0) for v in rep["profiles"].values())
    say(f"合计 {rep['total_docs']:,} 篇 · {rep['total_tokens']:,} token")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(rep, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        say(f"报告 → {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
