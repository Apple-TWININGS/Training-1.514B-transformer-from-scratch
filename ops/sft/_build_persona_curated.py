# -*- coding: utf-8 -*-
"""精选人设块：把「能教它说话」的留下，把「会让它撒谎/读不通」的剔掉。

背景（用户 2026-11-22 的判断，我认同）：人设数据是**对话脚手架**——
第一人称、情绪、关系称呼、日常叙事，这些正是 250M / S16 显得"有人情味"的来源。
所以不该一刀切删掉（v8.10 就是这么干的，书信 2/30 → 1/30）。

剔除规则只有两条：
  ① 事实硬伤：千亿参数 / 万卡集群 / 白天是 DeepSeek / 1.2 亿台设备 …（教它对外说假话）
  ② 读不通：断头句、语法崩、复读模板、过短/过长

输出：docs/sft/人设精选-20261122.jsonl
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

SRC = pathlib.Path("docs/sft")
OUT = pathlib.Path("docs/sft/人设精选-20261122.jsonl")

FILES = ["shen_picked_v2.jsonl", "shen_picked.jsonl", "shen_86.jsonl", "shen_sft_final_v2.jsonl",
         "identity_qa_v3.jsonl", "identity_qa_v2.jsonl", "identity_qa.jsonl",
         "longform_chenshen.jsonl", "longform_v1.jsonl", "chat_patch.jsonl",
         "shen_persona.jsonl", "shen_adv.jsonl"]

#: ① 事实硬伤（会教它对外撒谎，且不承载人情味）
FACT = re.compile(r"千亿参数|万卡集群|白天是\s*DeepSeek|1\.2\s*亿台设备|3\.8\s*亿款应用|"
                  r"中国 ?AI ?算法第一人|首席科学家")
#: ② 读不通
BROKEN = re.compile(r"^[个了的呢吧啊]|^，|^。|先别急着给自己贴标签|先别怪自己")
REP = re.compile(r"(.{6,12})\1{2,}")
CJK = re.compile(r"[\u4e00-\u9fff]")
SENT = re.compile(r"[^。！？!?]+[。！？!?]?")

seen: set[str] = set()


def ok(q: str, a: str) -> tuple[bool, str]:
    blob = q + a
    if FACT.search(blob):
        return False, "事实硬伤"
    if BROKEN.search(a.strip()):
        return False, "断头/模板"
    if REP.search(a):
        return False, "复读"
    n = len([s for s in SENT.findall(a) if s.strip()])
    if not (1 <= n <= 10):
        return False, "句数"
    if not (8 <= len(a) <= 600):
        return False, "长度"
    if len(CJK.findall(blob)) / max(len(blob), 1) < 0.6:
        return False, "非中文"
    if not any(k in blob for k in ("我", "你", "咱")):
        return False, "没有对话对象"
    h = hashlib.sha1(q.strip().encode("utf-8")).hexdigest()
    if h in seen:
        return False, "重复"
    seen.add(h)
    return True, ""


def main() -> None:
    kept, drop = [], {}
    for name in FILES:
        p = SRC / name
        if not p.is_file():
            print(f"  缺 {name}")
            continue
        n = 0
        for line in p.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if len(q) < 2 or len(a) < 2:
                continue
            good, why = ok(q, a)
            if good:
                kept.append({"prompt": q, "answer": a, "tag": "persona_curated"})
                n += 1
            else:
                drop[why] = drop.get(why, 0) + 1
        print(f"  {name:26s} 留 {n}")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept), encoding="utf-8")
    print(f"\n合计保留 {len(kept)} 条 → {OUT}（{OUT.stat().st_size/1024:.0f} KB）")
    print("剔除原因：" + " · ".join(f"{k} {v}" for k, v in sorted(drop.items(), key=lambda kv: -kv[1])))
    for r in kept[:3]:
        print(f"  样例 Q={r['prompt'][:40]!r} A={r['answer'][:70]!r}")


if __name__ == "__main__":
    main()
