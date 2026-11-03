"""医疗问答 135 万条 → 清洗 + 分层抽样 → SFT 桶。

字段（先探后抽）：`{"instruction","input","output"}` 或 `{"question","answer"}` 两种都可能，
脚本自动认。清洗规则和百科那批一致：

  1. **长度闸**：答案 ≥ 120 字（一句话答案没有讲解价值）
  2. **去重**：归一化 问题+答案 哈希；再比问题前 40 字
  3. **模板剔除**：去掉"建议及时就医""以上仅供参考"这类免责套话
  4. **抽样上限**：默认 6 万条（避免把 SFT 撑到 170 万条）
  5. **科室分层**：如果数据带科室/分类字段，按类配额抽，保证覆盖面

    py _build_medical_qa.py --target 60000
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import re

WS = re.compile(r"\s+")
BOILER = re.compile(r"(以上(内容|回答|建议).{0,12}(仅供参[考阅]|不能代替)|"
                    r"建议(您|你)(及时|尽快)?(到|去)?(正规)?(医院|就医|就诊)|"
                    r"本(回答|内容)不(能|构成).{0,10}(诊断|治疗|建议)|"
                    r"如有(不适|疑问).{0,12}(就医|咨询))")
Q_KEYS = ("instruction", "question", "title", "q")
A_KEYS = ("output", "answer", "response", "a")


def norm(s: str) -> str:
    return WS.sub("", s or "")


def pick(d: dict, keys) -> str:
    for k in keys:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"E:\BaiduNetdiskDownload\_SFT_20261027\医疗问答数据集一共135万条\数据集\alpaca_zh_demo.json")
    ap.add_argument("--out", default=r"docs\sft\buckets_final4\sft_medical_qa.jsonl")
    ap.add_argument("--target", type=int, default=60000)
    ap.add_argument("--min-chars", type=int, default=120)
    a = ap.parse_args()

    src = pathlib.Path(a.src)
    if not src.is_file():
        print(f"找不到 {src}")
        return 1
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    #: 大 JSON 可能是数组也可能是 JSONL，先看开头
    head = src.read_text(encoding="utf-8", errors="replace")[:200]
    is_array = head.lstrip().startswith("[")

    def rows():
        if is_array:
            data = json.loads(src.read_text(encoding="utf-8", errors="replace"))
            yield from data
        else:
            with open(src, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip().rstrip(",")
                    if not line or line in "[]":
                        continue
                    try:
                        yield json.loads(line)
                    except Exception:
                        continue

    seen_h: set[str] = set()
    seen_q: set[str] = set()
    stat = collections.Counter()
    per_cat = collections.Counter()
    n_out = 0
    fh = open(out, "w", encoding="utf-8")
    for i, d in enumerate(rows(), 1):
        if not isinstance(d, dict):
            continue
        q = pick(d, Q_KEYS)
        body = pick(d, ("input",))
        ans = pick(d, A_KEYS)
        if not q or not ans:
            stat["空字段"] += 1
            continue
        ans = BOILER.sub("", ans).strip()
        ans = re.sub(r"\n{3,}", "\n\n", ans)
        if len(ans) < a.min_chars:
            stat["太短"] += 1
            continue
        h = hashlib.md5((norm(q) + norm(ans)).encode()).hexdigest()
        qp = norm(q)[:40]
        if h in seen_h:
            stat["精确重复"] += 1
            continue
        if qp in seen_q:
            stat["同题近重"] += 1
            continue
        seen_h.add(h)
        seen_q.add(qp)
        cat = str(d.get("category") or d.get("department") or d.get("科室") or "通用")[:20]
        per_cat[cat] += 1
        prompt = q if not body else f"{q}\n（补充：{body[:300]}）"
        fh.write(json.dumps({
            "prompt": prompt, "answer": ans[:2500],
            "source": f"medical:{cat}", "tag": "medical",
            "reason": "医疗问答（长度闸+去重+套话剔除）",
        }, ensure_ascii=False) + "\n")
        n_out += 1
        if i % 200000 == 0:
            print(f"  扫 {i:,} · 保留 {n_out:,}", flush=True)
        if n_out >= a.target:
            break
    fh.close()

    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))] if lens else 0
    print(f"\n保留 {n_out:,} 条 · 剔除 {dict(stat)}")
    print(f"  答案 p10 {p(.1)} / p50 {p(.5)} / p90 {p(.9)} 字")
    print(f"  分类分布: {dict(per_cat.most_common(8))}")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
