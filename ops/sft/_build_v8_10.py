# -*- coding: utf-8 -*-
"""v8.10（2026-11-22 晚）：把 v8.9 改坏的三处回退掉，只留「像样回答」这一条目标。

v8.9 → v8.10 的三处差异（一次只改这三项，改完就能归因）：
  ① **删人设**：v8.9 里 685 行带「陈深 / 老姚 / 千亿参数 / 万卡集群」——那是 500M
     那轮**故意**做的 SFT 人设，不该继承到 1.5B。按关键词逐行剔除（不看 tag，
     因为人设散落在 chat_patch_* / doc_write / novel 好几个块里）。
  ② **删小说对话 4 万条**：`_build_v8_9.py` 从 002 抽的小说对是书面戏剧腔
     （`「」`、旁白、第二人称），跟「像微信聊天」正好相反。
  ③ **不砍超短答**：v8.9 砍掉了 30 字以下的短答，包括寒暄；而寒暄恰恰是
     「你好 / 在吗 / 谢谢」最需要的样本。全部保留。

保留：文书块上采样到 ~4%（书信 30 需要）、北京扩展 ×7、美食 ×3。
输出：/root/autodl-tmp/sft/v8_10.jsonl
"""
from __future__ import annotations

import json
import pathlib
import random
import re

SRC = pathlib.Path("/root/autodl-tmp/sft/v8_8.jsonl")
EXTRA_BJ = pathlib.Path("/root/autodl-tmp/sft/beijing_extra2.jsonl")
FOOD = pathlib.Path("/root/autodl-tmp/sft/food_extra.jsonl")
OUT = pathlib.Path("/root/autodl-tmp/sft/v8_10.jsonl")
DOC_TARGET_SHARE = 0.04
SENT = re.compile(r"[^。！？!?]+[。！？!?]?")

#: 人设指纹（S12/S16 那套 500M SFT 的东西，1.5B 不该有）
PERSONA = re.compile(
    r"陈深|老姚|夜神月|陈晨|陈念|千亿参数|万卡集群|黑框眼镜|恐龙睡衣|"
    r"从代码到人间|白天是\s*DeepSeek|第一监护人")


def n_sent(t: str) -> int:
    return len([s for s in SENT.findall(str(t or "")) if s.strip()])


def main() -> None:
    rnd = random.Random(20261122)
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8") if l.strip()]
    print(f"v8.8 {len(rows):,} 条")

    docs = [r for r in rows if str(r.get("tag") or "").startswith("doc_write")]
    rest = [r for r in rows if not str(r.get("tag") or "").startswith("doc_write")]
    print(f"文书 {len(docs):,} 条")

    #: ① 删人设
    kept, dropped_persona = [], 0
    for r in rest:
        blob = str(r.get("prompt") or "") + str(r.get("answer") or "")
        if PERSONA.search(blob):
            dropped_persona += 1
            continue
        kept.append(r)
    docs_clean, dropped_doc_persona = [], 0
    for r in docs:
        blob = str(r.get("prompt") or "") + str(r.get("answer") or "")
        if PERSONA.search(blob):
            dropped_doc_persona += 1
            continue
        docs_clean.append(r)
    print(f"删人设：正文块 {dropped_persona:,} 条 · 文书块 {dropped_doc_persona:,} 条")

    #: (v8.9 的「砍超短答」「砍超长答」在这里**不做**)

    #: ②b 美食块 ×3
    food = [json.loads(l) for l in FOOD.open(encoding="utf-8") if l.strip()] if FOOD.exists() else []
    food = [r for r in food if not PERSONA.search(str(r.get("prompt")) + str(r.get("answer")))] * 3
    print(f"美食块 {len(food):,} 条")

    #: ③ 北京扩展 ×7
    extra = [json.loads(l) for l in EXTRA_BJ.open(encoding="utf-8") if l.strip()] if EXTRA_BJ.exists() else []
    extra = [r for r in extra if not PERSONA.search(str(r.get("prompt")) + str(r.get("answer")))] * 7
    print(f"北京扩展 {len(extra):,} 条")

    #: ④ 文书补齐到 4%
    base_n = len(kept) + len(extra)
    need = int(base_n * DOC_TARGET_SHARE / (1 - DOC_TARGET_SHARE))
    rep = max(1, need // max(1, len(docs_clean)))
    doc_rows = docs_clean * rep
    print(f"文书 ×{rep} = {len(doc_rows):,} 条（目标 {DOC_TARGET_SHARE:.0%}）")

    out = kept + extra + food + doc_rows
    rnd.shuffle(out)
    sent = sorted(n_sent(r.get("answer")) for r in out)
    L = sorted(len(str(r.get("answer") or "")) for r in out)
    toks = sum(len(str(r.get("prompt") or r.get("answer") or "")) for r in out) / 1.6
    steps = int(toks * 1.2 / (8 * 1024))
    doc_share = len(doc_rows) / len(out)
    print(f"\n合计 {len(out):,} 条 · 文书占比 {doc_share:.1%}")
    print(f"句数 中位 {sent[len(sent)//2]} · 5–8 句 {sum(1 for x in sent if 5 <= x <= 8) / len(sent):.1%}"
          f" · 1–2 句 {sum(1 for x in sent if x <= 2) / len(sent):.1%}")
    print(f"答案中位 {L[len(L)//2]} 字 · 估算 {toks / 1e6:.0f}M token · 步数 {steps:,}")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out), encoding="utf-8")
    print(f"→ {OUT}（{OUT.stat().st_size / 1e6:.0f} MB）")


if __name__ == "__main__":
    main()
