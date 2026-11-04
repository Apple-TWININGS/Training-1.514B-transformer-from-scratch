"""Measure zh-wiki article length distribution from the HF `wikimedia/wikipedia`
`20231101.zh` rows API (no bulk download; ~15 requests * 100 rows).

Output: ops/corpus/_cache/wiki_rows_stats.json  (summary)
        ops/corpus/_cache/wiki_rows_sample.jsonl (raw sample, reused by the tokenizer probe)
"""
from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _net

NUM_ROWS = 1384748          # measured via datasets-server /size (2026-10-29)
LENGTH = 100                # rows API hard cap
OFFSETS = [0, 50_000, 100_000, 200_000, 300_000, 400_000, 500_000,
           650_000, 800_000, 950_000, 1_100_000, 1_200_000, 1_300_000, 1_380_000]

BASE = "https://datasets-server.huggingface.co/rows?dataset=wikimedia/wikipedia&config=20231101.zh&split=train"

# crude domain classifier on the title only (cross-check for the category-based count)
HIST = ("历史", "朝代", "王朝", "皇帝", "战争", "战役", "起义", "革命", "古代", "朝代",
        "朝代", "纪年", "帝国", "王国", "春秋", "战国", "秦", "汉", "唐", "宋", "元", "明", "清",
        "民国", "史记", "资治通鉴", "考古", "遗址", "文物", "墓葬", "陵", "碑", "出土")
GEO = ("地理", "省", "市", "县", "区", "山", "河", "湖", "江", "海", "岛", "洲", "国家",
       "城市", "地区", "盆地", "高原", "平原", "气候", "流域", "行政区")


def classify(title: str) -> str:
    if any(k in title for k in HIST):
        return "hist"
    if any(k in title for k in GEO):
        return "geo"
    return "other"


def main() -> None:
    rows = []
    for off in OFFSETS:
        url = f"{BASE}&offset={off}&length={LENGTH}"
        try:
            data = _net.fetch_json(url, timeout=90)
        except Exception as exc:  # noqa: BLE001
            print(f"  offset {off}: FAIL {type(exc).__name__} {exc}")
            continue
        got = data.get("rows", [])
        for item in got:
            row = item["row"]
            rows.append({"offset": off, "title": row.get("title", ""),
                         "chars": len(row.get("text", "")),
                         "bytes": len(row.get("text", "").encode("utf-8"))})
        print(f"  offset {off:>9}: {len(got)} rows")

    if not rows:
        raise SystemExit("no rows sampled")

    chars = [r["chars"] for r in rows]
    total_chars = sum(chars)
    mean = statistics.mean(chars)
    stubs = sum(1 for c in chars if c < 200)
    cls = {"hist": 0, "geo": 0, "other": 0}
    for r in rows:
        cls[classify(r["title"])] += 1

    summary = {
        "source": "datasets-server rows API, wikimedia/wikipedia 20231101.zh train",
        "num_rows_measured": NUM_ROWS,
        "rows_sampled": len(rows),
        "offsets": OFFSETS,
        "chars_total_sampled": total_chars,
        "chars_mean": round(mean, 1),
        "chars_median": statistics.median(chars),
        "chars_p10": sorted(chars)[len(chars) // 10],
        "chars_p90": sorted(chars)[int(len(chars) * 0.9)],
        "chars_max": max(chars),
        "stub_share_lt200": round(stubs / len(rows), 4),
        "utf8_bytes_per_char": round(sum(r["bytes"] for r in rows) / total_chars, 3),
        "est_total_chars": round(mean * NUM_ROWS / 1e9, 3),   # billions
        "est_total_utf8_gb": round(mean * NUM_ROWS * 3.0 / 1e9, 2),
        "title_keyword_share": {k: round(v / len(rows), 4) for k, v in cls.items()},
    }
    path = _net.save("wiki_rows_stats.json", summary)
    with open(os.path.join(_net.CACHE, "wiki_rows_sample.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("saved:", path)


if __name__ == "__main__":
    main()
