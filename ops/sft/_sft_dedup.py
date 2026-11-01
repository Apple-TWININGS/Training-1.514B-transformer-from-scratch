"""SFT 数据跨文件全量去重（8,976,523 条 → 唯一集）。

为什么跨文件才是重点
--------------------
54 个 `sft-qa5-*.json` 是「同一批素材 × 不同模板」的变体集。实测：
单文件内 8-gram 复读率 27–30%，**采样中 59.27% 的 (prompt, answer) 出现在多个文件里**。

三步（内存安全，峰值约 200 MB）
------------------------------
① 逐文件算 (prompt, answer) 的 blake2b-64 → 落盘 npy（8.98M × 8 B = 72 MB）
② 拼起来 argsort → 每个哈希的首次出现位置 → 换算成 (文件序号, 条目序号) 的保留集
③ 逐文件流式重写，只留保留的条目 → `sft-dedup/<原名>`

另加一道「同一 prompt 最多保留 K 个 answer」（默认 3）：模板变体常给出同一个 prompt 的
多个答案，超过 K 个的部分对训练贡献很小。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import time

import numpy as np

OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\sft_dedup_report.json")


def say(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def h8(s: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(re.sub(r"\s+", "", s).encode("utf-8"), digest_size=8).digest(),
        "little")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out")
    ap.add_argument("--dst", default=r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料\out_dedup")
    ap.add_argument("--work", default=r"D:\my_projects\_dsh_gpu\_sftdedup")
    ap.add_argument("--max-per-prompt", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    work = pathlib.Path(a.work)
    dst = pathlib.Path(a.dst)
    work.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("sft-qa5-*.json"))
    say(f"{len(files)} 个文件")

    # ── ① 逐文件算哈希 ────────────────────────────────────────
    hashes, prompts, counts = [], [], []
    for i, p in enumerate(files):
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("sft") or []
        n = len(items)
        ph = np.empty(n, dtype=np.uint64)
        pp = np.empty(n, dtype=np.uint64)
        for j, it in enumerate(items):
            pr = str(it.get("prompt") or "")
            an = str(it.get("answer") or "")
            ph[j] = h8(pr + "\x00" + an)
            pp[j] = h8(pr)
        np.save(work / f"h_{i:03d}.npy", ph)
        np.save(work / f"p_{i:03d}.npy", pp)
        hashes.append(ph)
        prompts.append(pp)
        counts.append(n)
        say(f"  哈希 [{i+1:2d}/{len(files)}] {p.name:28s} {n:>9,}")

    total = int(sum(counts))
    H = np.concatenate(hashes)
    del hashes
    say(f"总条目 {total:,}")

    # ── ② 全局首次出现 → 保留集 ────────────────────────────────
    order = np.argsort(H, kind="stable")
    Hs = H[order]
    first = np.ones(total, dtype=bool)
    first[1:] = Hs[1:] != Hs[:-1]
    keep_global = order[first]
    say(f"精确去重后 {len(keep_global):,} 条（去掉了 {total - len(keep_global):,} 条 = "
        f"{(total-len(keep_global))/total*100:.1f}%）")

    #: 同一 prompt 最多 K 个 answer（<=0 表示不限制）
    P = np.concatenate(prompts)
    del prompts
    keep_mask = np.zeros(total, dtype=bool)
    keep_mask[keep_global] = True
    if a.max_per_prompt <= 0:
        kept = int(keep_mask.sum())
        say(f"不做每-prompt 上限，保留 {kept:,} 条")
        rep = {"files": len(files), "total_items": total,
               "kept_after_exact_dedup": int(len(keep_global)),
               "kept_final": kept,
               "exact_dedup_pct": round((total - len(keep_global)) / total * 100, 2),
               "final_kept_pct": round(kept / total * 100, 2),
               "max_per_prompt": 0}
        OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        say(f"报告 → {OUT}")
        if a.dry_run:
            say("dry-run，不写文件")
            return 0
        dst.mkdir(parents=True, exist_ok=True)
        pos = 0
        tot_kept = 0
        for i, p2 in enumerate(files):
            n = counts[i]
            mask = keep_mask[pos:pos + n]
            pos += n
            d = json.loads(p2.read_text(encoding="utf-8"))
            items = d.get("sft") or []
            new_items = [it for it, k in zip(items, mask) if k]
            d["sft"] = new_items
            (dst / p2.name).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            tot_kept += len(new_items)
            say(f"  写出 {p2.name:28s} {len(new_items):>9,} / {n:,}")
        say(f"完成：{tot_kept:,} 条 → {dst}")
        return 0
    order2 = np.argsort(P, kind="stable")
    Ps = P[order2]
    seq = np.arange(total)
    #: 每组内的序号
    group_start = np.ones(total, dtype=bool)
    group_start[1:] = Ps[1:] != Ps[:-1]
    starts = np.flatnonzero(group_start)
    rank = seq - np.repeat(starts, np.diff(np.append(starts, total)))
    keep_mask &= (rank < a.max_per_prompt)
    kept = int(keep_mask.sum())
    say(f"每 prompt 最多 {a.max_per_prompt} 个 answer 后：{kept:,} 条"
        f"（再掉 {len(keep_global) - kept:,}）")

    rep = {"files": len(files), "total_items": total,
           "kept_after_exact_dedup": int(len(keep_global)),
           "kept_final": kept,
           "exact_dedup_pct": round((total - len(keep_global)) / total * 100, 2),
           "final_kept_pct": round(kept / total * 100, 2),
           "max_per_prompt": a.max_per_prompt}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    say(f"报告 → {OUT}")

    if a.dry_run:
        say("dry-run，不写文件")
        return 0

    # ── ③ 流式重写 ────────────────────────────────────────────
    dst.mkdir(parents=True, exist_ok=True)
    pos = 0
    tot_kept = 0
    for i, p in enumerate(files):
        n = counts[i]
        mask = keep_mask[pos:pos + n]
        pos += n
        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("sft") or []
        new_items = [it for it, k in zip(items, mask) if k]
        d["sft"] = new_items
        (dst / p.name).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        tot_kept += len(new_items)
        say(f"  写出 {p.name:28s} {len(new_items):>9,} / {n:,}")
    say(f"完成：{tot_kept:,} 条 → {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main() or 0)
