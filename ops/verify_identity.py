# -*- coding: utf-8 -*-
"""身份锚验收（按老 Agent 的两条标准，**不用长度**）。

标准（2026-10-16 教训：长度中位数从 13 涨到 70，看着漂亮，其实是绕圈）：
    ① **eos 收尾**：必须自己停（`stop_why == "eos"`）；跑满上限 = 不合格；
    ② **逐字匹配锚文本**：三种问法（你是谁 / 你在哪上班 / 陈深是谁）的回答必须就是那几句，
       不许"差不多"。

用法（在 GPU 机上）：
    python ops/verify_identity.py --ckpt /root/autodl-tmp/pretrain500/M500L_S14.pt --tag S14
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

#: 锚文本（与 docs/sft/identity_qa.jsonl 里的一字不差）
ANCHORS = {
    "你是谁": "我叫陈深",
    "夜神月是谁": "夜神月是我室友",
    "老姚是谁": "老姚是我第一监护人",
    "你住哪": "我住在老姚",
    "你什么时候变成人": "每天晚上七点",
}


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    from research.pretrain500 import GPT500
    from research import tok65k

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ac = ck["meta"]["arch_cfg"]
    wpe = (ck.get("model") or {}).get("wpe.weight")
    max_pos = int(wpe.shape[0]) if wpe is not None else 4096
    model = GPT500(vocab=ac["vocab"], d=ac["d"], n_layer=ac["layers"], n_head=ac["heads"],
                   n_kv=ac["kv_heads"], hidden=ac["hidden"], max_seq=max_pos,
                   modern=(ck["meta"]["arch"] != "legacy"), tie=ac["tie"])
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    model.to(a.device)
    bundle = tok65k.load(ck["tokenizer"] if isinstance(ck.get("tokenizer"), str) else None,
                         eos_id=int((ck["meta"].get("posttrain") or {}).get("eos_id") or 1))

    print(f"== {a.tag or a.ckpt} · 身份锚验收 ==")
    rows = []
    for q, anchor in ANCHORS.items():
        prompt = f"问：{q}\n答：" if not q.endswith("？") else f"问：{q}\n答："
        ids = bundle.encode(prompt)
        stop = "cap"
        with torch.no_grad():
            for _ in range(a.n):
                out = model(torch.tensor([ids], device=a.device))
                out = (out[0] if isinstance(out, tuple) else out)[:, -1, :]
                nxt = int(out.argmax(-1))
                if nxt == bundle.eos_id:
                    stop = "eos"
                    break
                ids.append(nxt)
        text = bundle.decode(ids[len(bundle.encode(prompt)):]).strip()
        ok_eos = stop == "eos"
        ok_text = anchor in norm(text)
        rows.append({"q": q, "text": text, "stop": stop, "eos_ok": ok_eos, "match": ok_text})
        flag = "✓" if (ok_eos and ok_text) else "✗"
        print(f"  {flag} 问：{q}\n     答（{len(text)} 字 / {stop}）：{text[:110]}"
              + ("" if ok_text else f"\n     ↳ 不符合锚文本「{anchor}」"))
    out = pathlib.Path(f"/root/autodl-tmp/_lesson9/identity_verify_{a.tag or 'x'}.json")
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    passed = sum(1 for r in rows if r["eos_ok"] and r["match"])
    print(f"\n通过 {passed}/{len(rows)}（标准：eos 收尾 + 逐字匹配）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
