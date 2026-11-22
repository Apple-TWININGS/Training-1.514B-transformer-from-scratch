# -*- coding: utf-8 -*-
"""v8.15 = v8.14（清洗）+ 9 个新增块。核心目标：**会说话 + 有常识实体**。

清洗（三处）：
  ① 删答案里含 11 位手机号的（会教它乱报号码）
  ② 删聊天类里"答案以我X开头"的（视角错乱：把用户台词当回答）
  ③ eq_safety 拒绝模板降采样 50%（v4plus 对"你好"都回"涉及版权"就是它太多）

新增（9 块，见 BLOCKS）：说话三层 / 百科实体 / 日常实体 / 心理哲学 /
人文经管辩论 / 错题补课 / K12 / wikidata。

去重：全局按 sha1(prompt)，块内已先去重过一遍。
"""
from __future__ import annotations

import collections
import hashlib
import json
import pathlib
import random
import re

BASE = pathlib.Path("/root/autodl-tmp/sft/v8_14.jsonl")
EXTRA = pathlib.Path("/root/autodl-tmp/sft/extra_20261122")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_15.jsonl")

BLOCKS = [
    ("说话三层-20261122.jsonl", "speech3", None, True),   # True = 允许重复（寒暄要反复出现）
    ("百科实体-20261122.jsonl", "wiki_entity", None, False),
    ("日常实体-20261122.jsonl", "wiki_daily", None, False),
    ("心理哲学-20261122.jsonl", "wiki_psyphilo", None, False),
    ("人文经管辩论-20261122.jsonl", "wiki_humanities", None, False),
    # 错题补课（原题）已按用户要求移除：610 的原题一律不喂
    ("k12切片-20261122.jsonl", "k12", None, False),
    ("wikidata切片-20261122.jsonl", "wikidata", None, False),
]

PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
FIRST = re.compile(r"^(我妈|我爸|我朋友|我同事|我室友|我老婆|我老公|我朋友|我姐|我哥|我妹|我弟)")
CHAT_TAGS = ("chat", "eq", "persona", "人设", "story", "故事", "greet", "寒暄")
RND = random.Random(20261122)


def load(path: pathlib.Path) -> list[dict]:
    if not path.is_file():
        print(f"  ⚠ 缺 {path}")
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def main() -> None:
    seen: set[str] = set()
    out: list[dict] = []
    drop = collections.Counter()

    # ---------- 底座 ----------
    base = load(BASE)
    eqs = []
    for r in base:
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        tag = str(r.get("tag") or "")
        if len(q) < 2 or len(a) < 4:
            drop["空/过短"] += 1
            continue
        if PHONE.search(a):
            drop["含11位手机号"] += 1
            continue
        if any(k in tag for k in CHAT_TAGS) and FIRST.match(a):
            drop["视角错乱(我X开头)"] += 1
            continue
        if tag == "eq_safety":
            eqs.append((q, a, tag))
            continue
        h = hashlib.sha1((q + "\x00" + a).encode()).hexdigest()
        if h in seen:
            drop["底座内重复"] += 1
            continue
        seen.add(h)
        out.append({"prompt": q, "answer": a, "tag": tag})
    # eq_safety 降采样一半
    RND.shuffle(eqs)
    keep = len(eqs) // 2
    for q, a, tag in eqs[:keep]:
        h = hashlib.sha1((q + "\x00" + a).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append({"prompt": q, "answer": a, "tag": tag})
    drop["eq_safety 降采样"] = len(eqs) - keep
    base_n = len(out)
    print(f"底座：{len(base):,} → 保留 {base_n:,}")
    for k, v in drop.items():
        print(f"    {k}: -{v}")

    # ---------- 新增块 ----------
    add_n = {}
    for fname, label, cap, no_dedupe in BLOCKS:
        rows = load(EXTRA / fname)
        n = 0
        for r in rows:
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if len(q) < 2 or len(a) < 4:
                continue
            if PHONE.search(a):
                continue
            h = hashlib.sha1((q + "\x00" + a).encode()).hexdigest()
            if not no_dedupe:
                if h in seen:
                    continue
                seen.add(h)
            out.append({"prompt": q, "answer": a, "tag": str(r.get("tag") or label)})
            n += 1
            if cap and n >= cap:
                break
        add_n[label] = n
        print(f"  {label:16s} {n:>6d}（源 {len(rows):,}）")

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    toks = sum(len(str(r["prompt"])) + len(str(r["answer"])) for r in out) / 1.6
    print(f"\n合计 {len(out):,} 条（底座 {base_n:,} + 新增 {len(out)-base_n:,} = {(len(out)-base_n)/len(out):.0%}）")
    print(f"估算 {toks/1e6:.0f}M token · 1 遍 {int(toks/8192):,} 步 · 2 遍 {int(toks/8192)*2:,} 步")
    print(f"→ {OUT}（{OUT.stat().st_size/1e6:.0f} MB）")


if __name__ == "__main__":
    main()
