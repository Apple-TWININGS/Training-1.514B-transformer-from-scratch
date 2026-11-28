# -*- coding: utf-8 -*-
"""象屿-印尼 OSS 专用 SFT 数据包（给 021 上另一个 agent 用，2026-11-28）。

从 v5 专业版池子里挑「象屿/印尼/镍冶炼/关务贸易/招投标/印尼规章/公司制度/工程设备/合规/财税/安全/翻译」
相关块 + 通用 replay；按 tag 分层留 300 条做 heldout 评测，不参与训练。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random

RND = random.Random(20261128)
V5 = "/root/autodl-tmp/sft/sft_pro_v5.json"
D4C = "/root/autodl-tmp/ladder_d4c.jsonl"
OUT = pathlib.Path("/root/autodl-tmp/xiangyu_oss_pack")
CAPS = {
    "xiangyu": 5481,
    "ind_lang": 5000,
    "nickel_smelting": 8000,
    "customs_trade": 6000,
    "bidding_engineering": 4000,
    "id_regs": 8000,
    "company_policy": 3500,
    "construction_mgmt": 4000,
    "equipment_mgmt": 4000,
    "audit_compliance": 4000,
    "finance_tax": 3500,
    "safety": 3000,
    "translation": 3000,
}
REPLAY_CAP = 12000
HELDOUT_PER_TAG = 25


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.load(open(V5, encoding="utf-8"))
    rows = d["sft"] if isinstance(d, dict) else d
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(str(r.get("tag") or "?"), []).append(r)

    train, held = [], []
    for tag, cap in CAPS.items():
        rs = list(by.get(tag, []))
        RND.shuffle(rs)
        picked = []
        for r in rs:
            q = str(r.get("prompt") or "").strip()
            a = str(r.get("answer") or "").strip()
            if q and a:
                picked.append({"prompt": q, "answer": a, "tag": tag})
            if len(picked) >= cap + HELDOUT_PER_TAG:
                break
        held += picked[:HELDOUT_PER_TAG]
        train += picked[HELDOUT_PER_TAG:]
        print(f"{tag:22s} train={len(picked[HELDOUT_PER_TAG:])} held={len(picked[:HELDOUT_PER_TAG])}")

    # 通用 replay（d4c 随机，保留工具/安全/通识）
    rep = []
    for line in pathlib.Path(D4C).open(encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        q = str(r.get("prompt") or "").strip()
        a = str(r.get("answer") or "").strip()
        if q and a:
            rep.append({"prompt": q, "answer": a, "tag": "replay_" + str(r.get("tag") or "d4c")})
    RND.shuffle(rep)
    train += rep[:REPLAY_CAP]

    def dedupe(rs):
        seen, out = set(), []
        for r in rs:
            k = hashlib.sha1((r["prompt"] + "\x00" + r["answer"]).encode()).hexdigest()
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
        RND.shuffle(out)
        return out

    train = dedupe(train)
    held = dedupe(held)
    (OUT / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train), encoding="utf-8")
    (OUT / "heldout300.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in held), encoding="utf-8")
    steps = max(400, len(train) * 257 // 8192)
    (OUT / "steps.txt").write_text(str(steps), encoding="utf-8")
    print("train:", len(train), "| heldout:", len(held), "| steps:", steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
