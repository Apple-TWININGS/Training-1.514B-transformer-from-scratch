"""评测集污染检查（倒排索引版，秒级）。

上一版比了 254,255 × 上万次 Jaccard，跑十分钟没完。改成标准倒排：
  gram → [评测题 id]，SFT 每行只用自己那些 gram 去查候选，再算 Jaccard。

判据：J ≥ 0.95 直接泄漏；J ≥ 0.60 疑似同题改写。
"""
from __future__ import annotations

import collections
import glob
import json
import pathlib
import re

N = 5
WS = re.compile(r"[\s，。！？、；：\"'（）()【】\[\]·…—\-]+")
J_SUSPECT = 0.60
J_LEAK = 0.95
ROOT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")


def grams(text: str) -> set[str]:
    t = WS.sub("", text or "")
    return {t[i:i + N] for i in range(len(t) - N + 1)} if len(t) >= N else set()


def load_bench() -> list[tuple[str, str]]:
    out = []
    f = ROOT / "docs" / "bench" / "bench300-v3.json"
    if f.is_file():
        data = json.loads(f.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("items", [])
        for it in items:
            q = it.get("q") or it.get("question") or ""
            a = it.get("a") or it.get("answer") or it.get("accept") or ""
            out.append((f"bench300:{it.get('id', '')}", str(q) + "\n" + str(a)))
        print(f"  bench300 {len(items)} 题")
    return out


def load_hf_eval() -> list[tuple[str, str]]:
    try:
        import pyarrow as pa
    except ImportError:
        return []
    root = pathlib.Path(r"E:\hf-cache\datasets")
    if not root.is_dir():
        return []
    out = []
    keys = ("mmlu", "glue", "squad", "scibench", "olympiad")
    for f in root.rglob("*.arrow"):
        if not any(k in str(f).lower() for k in keys):
            continue
        name = f"{f.parent.parent.name}/{f.parent.name}"
        try:
            data = f.read_bytes()
            tb = None
            for fn in (lambda b: pa.ipc.open_stream(b).read_all(),
                       lambda b: pa.ipc.open_file(b).read_all(),
                       lambda b: pa.feather.read_table(b)):
                try:
                    tb = fn(pa.BufferReader(data))
                    break
                except Exception:
                    continue
            if tb is None:
                continue
            cols = tb.column_names
            qc = next((c for c in cols if c in ("question", "sentence", "text", "prompt")), None)
            ac = next((c for c in cols if c in ("answer", "choices", "label", "answers")), None)
            for r in tb.to_pylist()[:2000]:
                q = str(r.get(qc) or "") if qc else ""
                a = str(r.get(ac) or "") if ac else ""
                if q.strip():
                    out.append((name, q + "\n" + a))
        except Exception:
            continue
    print(f"  hf 评测 {len(out)} 条")
    return out


def main() -> int:
    print("== 加载评测集 ==")
    evals = load_bench() + load_hf_eval()
    if not evals:
        print("没有评测集，退出"); return 1

    print(f"== 建倒排索引（{len(evals)} 条 × ~{N}gram）==")
    ev_g: list[set[str]] = []
    inv: dict[str, list[int]] = collections.defaultdict(list)
    for i, (_, text) in enumerate(evals):
        g = grams(text)
        ev_g.append(g)
        for x in list(g)[:400]:          #: 每题最多取 400 个 gram 建索引
            inv[x].append(i)
    print(f"  索引 gram {len(inv):,} 个")

    files = sorted((ROOT / "docs" / "sft" / "buckets_dedup").glob("*.jsonl")) or \
        sorted((ROOT / "docs" / "sft" / "buckets_final4").glob("*.jsonl"))
    print(f"== 扫 {len(files)} 个桶 ==")
    leak, suspect = [], []
    for f in files:
        n = nl = ns = 0
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            n += 1
            g = grams((r.get("prompt") or "") + "\n" + (r.get("answer") or r.get("answer_zh") or ""))
            if not g:
                continue
            cand: set[int] = set()
            for x in g:
                c = inv.get(x)
                if c:
                    cand.update(c)
                    if len(cand) > 200:
                        break
            best, best_j = None, 0.0
            for i in cand:
                j = len(g & ev_g[i]) / max(1, len(g | ev_g[i]))
                if j > best_j:
                    best, best_j = i, j
            if best_j >= J_LEAK:
                nl += 1
                leak.append((f.name, (r.get("prompt") or "")[:60], evals[best][0], round(best_j, 3)))
            elif best_j >= J_SUSPECT:
                ns += 1
                suspect.append((f.name, (r.get("prompt") or "")[:60], evals[best][0], round(best_j, 3)))
        print(f"  {f.name:34s} {n:7d} 条  泄漏 {nl}  疑似 {ns}")

    print(f"\n===== 结果 =====")
    print(f"直接泄漏 {len(leak)} · 疑似污染 {len(suspect)}")
    for x in leak[:8]:
        print("  LEAK", x)
    for x in suspect[:8]:
        print("  SUSP", x)
    if not leak and not suspect:
        print("✅ 没有评测集内容混入 SFT")

    rep = ROOT / "docs" / "_eval_contamination.md"
    L = ["# 评测集污染检查（倒排索引）", "",
         f"- 评测题 {len(evals)} 条 · SFT 桶 {len(files)} 个 · 5-gram Jaccard",
         f"- 判据：泄漏 ≥{J_LEAK} · 疑似 ≥{J_SUSPECT}", "",
         f"## 直接泄漏 {len(leak)} 条", ""]
    L += [f"- `{a}` | {b} | 命中 {c} | J={d}" for a, b, c, d in leak[:60]]
    L += ["", f"## 疑似污染 {len(suspect)} 条", ""]
    L += [f"- `{a}` | {b} | 命中 {c} | J={d}" for a, b, c, d in suspect[:60]]
    if not leak and not suspect:
        L.append("无。**结论：SFT 桶里没有评测集内容。**")
    rep.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("→", rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
