"""pair_v8 深度清洗：精确去重 + 近似去重 + 质量过滤 + 防污染 + 替换符清理。

为什么不能只靠合并脚本
----------------------
`_merge_pair_v8.py` 只做了「精确去重 + bench_logic 排除」。这次补上：

1. **近似去重**：同一问题的不同措辞、同一答案的模板变体（前缀判据）
   —— 只用精确匹配去不掉，会让模型把同一句话学 N 遍
2. **U+FFFD 清理**：审计发现 17 条训练数据含替换符（教材 OCR 残留）
3. **质量过滤**：答案过短、纯符号、复读
4. **CoT 特有过滤**：CoT 答案里如果只是「答案：X」没有推导，不算 CoT

判据全部可解释，不做黑箱。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

WS = re.compile(r"\s+")
FFFD = "\ufffd"

SRC_FINAL6 = pathlib.Path("/root/autodl-tmp/sft/final6")
SRC_IDREG = pathlib.Path("/root/autodl-tmp/sft/sft_id_regs.jsonl")
SRC_COT = pathlib.Path("/root/autodl-tmp/cot_bins")          #: 已切好，但 SFT 要原文
SRC_COT_RAW = pathlib.Path("/root/autodl-tmp/dl/cot")
BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
OUT = pathlib.Path("/root/autodl-tmp/sft/pair_v8_clean.json")
REPORT = pathlib.Path("/root/autodl-tmp/sft/pair_v8_clean_report.json")

NGRAM = 5
J_BLOCK = 0.60
PROMPT_PREFIX = 40          #: 问题前缀相同即视为近似重复（与 _dedupe_sft.py 一致）
ANSWER_PREFIX = 80          #: **必须同时**比答案前缀，否则法务问答会被整批误杀
MIN_ANSWER = 30
MAX_ANSWER = 12000


def norm(t: str) -> str:
    return WS.sub("", t or "")


def grams(t: str, n: int = NGRAM) -> set[str]:
    s = norm(t)
    return {s[i:i + n] for i in range(len(s) - n + 1)} if len(s) >= n else set()


def jac(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def load_bench() -> list[tuple[str, set[str]]]:
    d = json.loads(BENCH.read_text(encoding="utf-8"))
    return [(it["id"], grams(it["q"])) for it in d["items"]]


def quality_ok(p: str, a: str) -> tuple[bool, str]:
    if FFFD in p or FFFD in a:
        return False, "含U+FFFD"
    if "\x00" in p or "\x00" in a:
        return False, "含NUL"
    if len(a) < MIN_ANSWER:
        return False, "答案过短"
    if len(a) > MAX_ANSWER:
        return False, "答案过长"
    #: 答案里可打印字符占比（防乱码/二进制残留）
    printable = sum(1 for ch in a if ch.isprintable() or ch in "\n\t")
    if printable / max(len(a), 1) < 0.9:
        return False, "非可打印字符过多"
    #: 纯符号/纯标点
    if sum(1 for ch in a if ch.isalnum()) < 10:
        return False, "几乎无实义字符"
    #: 复读：整段里最长重复子串占比过高（简易判据）
    if len(a) > 200:
        head = norm(a[:100])
        if head and a.count(head[:50]) >= 6:
            return False, "复读"
    return True, ""


def iter_sft(path: pathlib.Path, tag: str):
    if not path.is_file():
        return
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        p, a = (r.get("prompt") or "").strip(), (r.get("answer") or "").strip()
        if p and a:
            yield p, a, r.get("tag") or tag


def iter_cot(max_n: int):
    """从原始 JSON 取 CoT（比从 bin 反解更可靠）。"""
    spec = [("MetaMathQA-395K.json", "query", "response"),
            ("MathInstruct.json", "instruction", "output")]
    n = 0
    for fname, qk, ak in spec:
        p = SRC_COT_RAW / fname
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            data = data.get("data") or []
        for r in data:
            if n >= max_n:
                return
            if not isinstance(r, dict):
                continue
            q, a = str(r.get(qk) or "").strip(), str(r.get(ak) or "").strip()
            if not q or not a:
                continue
            #: CoT 必须真有推导，否则退化成普通数学 QA
            if not any(k in a for k in ("=", "Step", "步骤", "因此", "所以", "First", "Then")):
                continue
            yield q, a, "cot_math"
            n += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cot", type=int, default=200_000)
    a = ap.parse_args()

    bench = load_bench()
    print(f"防污染基准 {len(bench)} 题 · 近似去重判据 prompt前{PROMPT_PREFIX} + answer前{ANSWER_PREFIX}")

    sources = collections.defaultdict(list)
    for f in sorted(SRC_FINAL6.glob("*.jsonl")):
        if f.stem == "sft_id_regs":
            continue
        for p, ans, tag in iter_sft(f, f.stem):
            sources["final6"].append((p, ans, tag))
    if SRC_IDREG.is_file():
        for p, ans, tag in iter_sft(SRC_IDREG, "id_regs"):
            sources["id_regs"].append((p, ans, tag))
    sources["cot_math"] = list(iter_cot(a.max_cot))
    for k, v in sources.items():
        print(f"  原始 {k}: {len(v):,} 条")

    dropped = collections.Counter()
    kept, seen_exact = [], set()
    seen_prompt: dict[str, str] = {}     #: prompt前40 → answer前80（近似去重键）

    for name, rows in sources.items():
        for p, ans, tag in rows:
            #: ① 防污染
            g = grams(p)
            if any(jac(g, bg) >= J_BLOCK for _, bg in bench):
                dropped[f"{name}/污染"] += 1
                continue
            #: ② 质量
            ok, why = quality_ok(p, ans)
            if not ok:
                dropped[f"{name}/{why}"] += 1
                continue
            #: ③ 精确去重
            h = hashlib.md5((norm(p)[:200] + "\x00" + norm(ans)[:200]).encode()).hexdigest()
            if h in seen_exact:
                dropped[f"{name}/精确重复"] += 1
                continue
            #: ④ 近似去重：问题前缀 + 答案前缀**同时**相同才算重复
            #:    （只比问题前缀会误杀「根据《…法》第 N 条」这类正常法务问答）
            pk = norm(p)[:PROMPT_PREFIX]
            ak = norm(ans)[:ANSWER_PREFIX]
            if pk and seen_prompt.get(pk) == ak:
                dropped[f"{name}/近似重复"] += 1
                continue
            seen_exact.add(h)
            seen_prompt.setdefault(pk, ak)
            kept.append({"prompt": p, "answer": ans, "tag": tag})

    per_tag = collections.Counter(r["tag"] for r in kept)
    OUT.write_text(json.dumps({"sft": kept}, ensure_ascii=False), encoding="utf-8")
    REPORT.write_text(json.dumps({
        "kept": len(kept), "per_tag": dict(per_tag), "dropped": dict(dropped),
        "criteria": {"J_BLOCK": J_BLOCK, "PROMPT_PREFIX": PROMPT_PREFIX,
                     "ANSWER_PREFIX": ANSWER_PREFIX, "MIN_ANSWER": MIN_ANSWER},
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    total_raw = sum(len(v) for v in sources.values())
    print(f"\n原始合计 {total_raw:,} → 清洗后 **{len(kept):,}**"
          f"（剔除 {total_raw-len(kept):,} = {(total_raw-len(kept))/max(total_raw,1)*100:.1f}%）")
    print("\n剔除原因：")
    for k, v in sorted(dropped.items(), key=lambda kv: -kv[1]):
        print(f"  {v:7,}  {k}")
    print("\n保留按来源：")
    for k, v in per_tag.most_common(12):
        print(f"  {v:7,}  {k}")
    print(f"\n→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
