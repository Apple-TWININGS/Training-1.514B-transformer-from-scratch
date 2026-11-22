# -*- coding: utf-8 -*-
"""v8.16 = v8.15 底座 + 四条件配方调整 + 补课块（并进 8.16，不另开 8.17）。

配方来源（今日单项冠军分析）：
  · 英语 83% 的配方 → english 块 ×2
  · 代码 36% 的配方 → code_exec ×2，同时 html/css/js 块减半
  · 工具 46% 的配方 → 再补 5,000 条 tool 专项（_tech/tool_*）
  · 共情 94% 的配方 → eq 块保持不动
再加上 v816 补课块：推理 320 / 代码 536 / 英文 598 / 创作 120 / 抗幻觉 150 / 格式 60 / 安全 60 / 时间 50 / 断言 40
"""
import collections
import hashlib
import json
import pathlib
import random

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_15.jsonl")
EXTRA = pathlib.Path("/root/autodl-tmp/sft/extra_20261122/v816补课-20261123.jsonl")
TECH = pathlib.Path("/root/autodl-tmp/sft/_tech")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_16.jsonl")
RND = random.Random(20261123)


def load(p: pathlib.Path) -> list[dict]:
    if not p.is_file():
        print(f"  ⚠ 缺 {p}")
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def main() -> None:
    base = load(BASE)
    print(f"底座 v8.15：{len(base):,} 条")

    seen = set()
    out = []
    up_english = up_code = 0
    drop_html = 0
    for r in base:
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        tag = str(r.get("tag") or "")
        h = hashlib.sha1((q + "\x00" + a).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        # html/css/js 代码块减半
        if tag.startswith("code_html") and RND.random() < 0.5:
            drop_html += 1
            continue
        out.append(r)
        # english ×2
        if tag.startswith("english"):
            out.append(r)
            up_english += 1
        # code_exec ×2
        if tag == "code_exec":
            out.append(r)
            up_code += 1
    print(f"  上调 english +{up_english} · code_exec +{up_code} · 砍 html 代码块 -{drop_html}")

    # tool 专项 +5000
    tool_rows = []
    for f in ("tool_args.jsonl", "tool_multistep.jsonl", "tool_seq.jsonl",
              "tool_state.jsonl", "tool_no_call.jsonl", "tool_refuse.jsonl"):
        tool_rows += load(TECH / f)
    RND.shuffle(tool_rows)
    n_tool = 0
    for r in tool_rows:
        if n_tool >= 5000:
            break
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if len(q) < 2 or len(a) < 10:
            continue
        h = hashlib.sha1((q + "\x00" + a).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({"prompt": q, "answer": a, "tag": "v816_tool_boost"})
        n_tool += 1
    print(f"  tool 专项 +{n_tool}")

    extra = load(EXTRA)
    n_extra = 0
    for r in extra:
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        h = hashlib.sha1((q + "\x00" + a).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(r)
        n_extra += 1
    print(f"  补课块 +{n_extra}（源 {len(extra)}）")

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    toks = sum(len(str(r["prompt"])) + len(str(r["answer"])) for r in out) / 1.6
    print(f"\n合计 {len(out):,} 条（底座 {len(base):,} + 净增 {len(out)-len(base):,}）")
    print(f"估算 {toks/1e6:.0f}M token · 1 遍 {int(toks/8192):,} 步 · 2 遍 {int(toks/8192)*2:,} 步")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")
    c = collections.Counter(str(r.get("tag")) for r in out)
    print("  top tags:", c.most_common(8))


if __name__ == "__main__":
    main()
