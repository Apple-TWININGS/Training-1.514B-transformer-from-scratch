"""医疗 QA 重新抽样：修「只扫了文件开头 6 万行」的偏差。

文件是 **1.9 GB 的 JSON 数组**（`[ {...}, {...} ]`，pretty-print、CRLF），
直接 `json.loads` 要 10 GB 以上内存，所以用**流式解析 + 等距抽样**：

  逐块读 64 MB → 按 `{}` 深度切出完整对象 → 每 k 条取 1 条

这样 6 万条均匀覆盖整个 135 万条，而不是开头那一段。

    py _build_medical_qa_v2.py --stride 20 --target 60000
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import pathlib
import re

WS = re.compile(r"\s+")
BOILER = re.compile(r"(以上(内容|回答|建议).{0,12}(仅供参[考阅]|不能代替)|"
                    r"建议(您|你)(及时|尽快)?(到|去)?(正规)?(医院|就医|就诊)|"
                    r"本(回答|内容)不(能|构成).{0,10}(诊断|治疗|建议)|"
                    r"如有(不适|疑问).{0,12}(就医|咨询))")


def iter_objects(path: pathlib.Path, chunk_mb: int = 64):
    """流式产出 JSON 数组里的每个对象（字符串感知的括号计数）。"""
    buf = ""
    depth = 0
    in_str = False
    esc = False
    start = -1
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(chunk_mb << 20)
            if not chunk:
                break
            buf += chunk
            i = 0
            n = len(buf)
            while i < n:
                ch = buf[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    if depth == 0:
                        start = i
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0 and start >= 0:
                        yield buf[start:i + 1]
                        start = -1
                i += 1
            #: 只保留未完成的尾巴
            if start >= 0:
                buf = buf[start:]
                start = -1
            else:
                buf = ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"E:\BaiduNetdiskDownload\_SFT_20261027\医疗问答数据集一共135万条\数据集\alpaca_zh_demo.json")
    ap.add_argument("--out", default=r"docs\sft\buckets_final5\sft_medical_qa.jsonl")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--target", type=int, default=60000)
    ap.add_argument("--min-chars", type=int, default=120)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from json_stream import iter_objects

    seen_h: set[str] = set()
    seen_q: set[str] = set()
    stat = collections.Counter()
    n_in = n_out = 0

    with open(out, "w", encoding="utf-8") as fh:
        for i, d in enumerate(iter_objects(str(a.src))):
            n_in += 1
            if i % a.stride:
                continue
            if n_out >= a.target:
                break
            q = (d.get("instruction") or d.get("question") or "").strip()
            body = (d.get("input") or "").strip()
            ans = BOILER.sub("", (d.get("output") or d.get("answer") or "")).strip()
            ans = re.sub(r"\n{3,}", "\n\n", ans)
            if not q or not ans:
                stat["空字段"] += 1
                continue
            if len(ans) < a.min_chars:
                stat["太短"] += 1
                continue
            h = hashlib.md5((WS.sub("", q) + WS.sub("", ans)).encode()).hexdigest()
            qp = WS.sub("", q)[:40]
            if h in seen_h:
                stat["精确重复"] += 1
                continue
            if qp in seen_q:
                stat["同题近重"] += 1
                continue
            seen_h.add(h)
            seen_q.add(qp)
            prompt = q if not body else f"{q}\n（补充：{body[:300]}）"
            fh.write(json.dumps({"prompt": prompt, "answer": ans[:2500],
                                 "source": f"medical:{d.get('id','')}",
                                 "tag": "medical",
                                 "reason": "医疗问答（等距抽样，覆盖全文件）"},
                                ensure_ascii=False) + "\n")
            n_out += 1
            if n_out % 10000 == 0:
                print(f"  已收 {n_out:,}（扫过 {n_in:,}）", flush=True)

    lens = []
    for line in open(out, encoding="utf-8"):
        lens.append(len(json.loads(line)["answer"]))
    lens.sort()
    p = lambda q: lens[min(len(lens) - 1, int(q * len(lens)))] if lens else 0
    print(f"\n扫过 {n_in:,} 条 · 收 {n_out:,} 条（stride={a.stride}）")
    print(f"  剔除 {dict(stat)}")
    print(f"  答案 p10 {p(.1)} / p50 {p(.5)} / p90 {p(.9)} 字")
    print(f"→ {out} ({out.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
