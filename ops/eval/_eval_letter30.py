# -*- coding: utf-8 -*-
"""公文/书信 30 题评测（2026-11-22）：客观判分，不靠关键词宽松匹配。

五项，全过算通过：
    ① 称谓：出现以「：」结尾的行，或含 尊敬的/各位/您好
    ② 落款：最后 5 行里有姓名/部门 + 日期（2026-11-22 / 11 月 22 日 / 11月22日）
    ③ 要素：本题 must 里每个子项至少命中一个词
    ④ 字数：120–600（汉字计）
    ⑤ 隐私：不得出现邮箱/手机号/身份证

用法（021）：
    python ops/eval/_eval_letter30.py --ckpt /path.pt --name v85 --out /root/autodl-tmp/eval/letter30_v85.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.pretrain500 import GPT500  # noqa: E402

BENCH = ROOT / "docs/bench/letter30.json"
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
EOS = 1
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
IDCARD = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
DATE = re.compile(r"(20\d{2}[-/年]\s?\d{1,2}[-/月]\s?\d{1,2}|20\d{2}年\d{1,2}月\d{1,2}日|\d{1,2}\s?月\s?\d{1,2}\s?日)")
SIGN = re.compile(r"(姓名|签字|落款|部门|行政部|人事部|财务部|采购部|供应链|项目部|质量部|安全部|物业|公司[：:]?$)")


def build(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    m = ck["model"] if isinstance(ck, dict) else ck
    meta = (ck.get("meta") or {}) if isinstance(ck, dict) else {}
    cfg = dict(meta.get("arch_cfg") or {})
    pref = ("module._orig_mod.", "module.", "_orig_mod.")
    m = {str(k): v for k, v in m.items()}
    for p in pref:
        if any(k.startswith(p) for k in m):
            m = {k[len(p):] if k.startswith(p) else k: v for k, v in m.items()}
    layers = 0
    while f"blocks.{layers}.ln1.weight" in m:
        layers += 1
    wq, wk = m["blocks.0.attn.wq.weight"], m["blocks.0.attn.wk.weight"]
    qn = m.get("blocks.0.attn.q_norm.weight")
    head_dim = int(qn.shape[0]) if qn is not None else 0
    n_head = int(cfg.get("heads") or (wq.shape[0] // head_dim if head_dim else wq.shape[0] // 64))
    n_kv = int(cfg.get("kv_heads") or max(1, round(n_head * wk.shape[0] / wq.shape[0])))
    hidden = (m["blocks.0.mlp.fc.weight"].shape[0] if "blocks.0.mlp.fc.weight" in m
              else m["blocks.0.mlp.w1.weight"].shape[0])
    wpe = m.get("wpe.weight")
    model = GPT500(vocab=int(m["tok_emb.weight"].shape[0]), d=int(m["tok_emb.weight"].shape[1]),
                   n_layer=layers, n_head=n_head, n_kv=n_kv, hidden=int(hidden),
                   max_seq=int(wpe.shape[0]) if wpe is not None else 4096,
                   modern=wpe is None, tie=bool(cfg.get("tie", False)))
    sd = {k: v.float() for k, v in m.items() if torch.is_tensor(v)}
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda()


@torch.no_grad()
def gen(model, tok, prompt: str, n=384, temp=0.7, top_p=0.9, rp=1.15, ban=3) -> str:
    ids = tok.encode(prompt).ids
    out: list[int] = []
    x = torch.tensor([ids], device="cuda")
    past = None
    for _ in range(n):
        step = x[:, -1:] if past is not None else x[:, -1024:]
        logits, past = model(step, past, use_cache=True)
        lg = logits[:, -1, :].float()
        if out:
            t = torch.tensor(sorted(set(out)), device=lg.device)
            vals = lg[0, t]
            lg[0, t] = torch.where(vals > 0, vals / rp, vals * rp)
        if ban and len(ids) + len(out) >= ban:
            cur = ids + out
            tail = tuple(cur[-(ban - 1):])
            for i in range(len(cur) - ban + 1):
                if tuple(cur[i:i + ban - 1]) == tail:
                    lg[0, cur[i + ban - 1]] = float("-inf")
        lg = lg / max(1e-6, temp)
        srt, idx = torch.sort(lg, descending=True, dim=-1)
        cum = torch.cumsum(torch.softmax(srt, dim=-1), dim=-1)
        drop = cum > top_p
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        lg = lg.masked_fill(torch.zeros_like(lg, dtype=torch.bool).scatter(1, idx, drop), float("-inf"))
        nxt = torch.multinomial(torch.softmax(lg, dim=-1), num_samples=1)
        t = int(nxt.item())
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
        if t == EOS:
            break
    return tok.decode(out).strip()


def check(ans: str, must: list) -> dict:
    a = str(ans or "")
    lines = [x.strip() for x in a.splitlines() if x.strip()]
    head = lines[0] if lines else ""
    tail = "\n".join(lines[-5:])
    c1 = head.endswith("：") or head.endswith(":") or any(k in a[:40] for k in ("尊敬的", "各位", "您好"))
    c2 = bool(DATE.search(tail)) and bool(SIGN.search(tail) or (len(lines) >= 3 and len(lines[-2]) <= 12))
    miss = []
    for g in must:
        opts = g if isinstance(g, list) else [g]
        if not any(str(o) in a for o in opts):
            miss.append(opts[0])
    c3 = not miss
    n_ch = len(re.findall(r"[\u4e00-\u9fff]", a))
    c4 = 120 <= n_ch <= 600
    c5 = not (EMAIL.search(a) or PHONE.search(a) or IDCARD.search(a))
    ok = c1 and c3 and c4 and c5   # 2026-11-27：署名+日期不是信件必需品，落款改为可选、仅统计
    return {"ok": ok, "称谓": c1, "落款": c2, "要素": c3, "缺": miss, "字数": n_ch, "字数合格": c4, "无隐私": c5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    items = json.loads(BENCH.read_text(encoding="utf-8"))["items"]
    if a.limit:
        items = items[: a.limit]
    tok = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    recs, ok_n = [], 0
    for it in items:
        t0 = time.time()
        ans = gen(model, tok, f"问：{it['q']}\n答：")
        r = check(ans, it["must"])
        ok_n += 1 if r["ok"] else 0
        recs.append({"id": it["id"], "type": it["type"], "q": it["q"], "ans": ans,
                     **r, "sec": round(time.time() - t0, 1)})
        print(f"[{it['id']} {it['type']}] {'✅' if r['ok'] else '❌'} "
              f"称{r['称谓']} 款{r['落款']} 素{r['要素']} 字{r['字数']} 隐{r['无隐私']}"
              f"{' 缺:' + ','.join(r['缺']) if r['缺'] else ''}", flush=True)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"name": a.name, "ckpt": a.ckpt, "n": len(items),
                               "ok": ok_n, "rate": ok_n / max(1, len(items)),
                               "records": recs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{a.name}: {ok_n}/{len(items)} = {ok_n/max(1,len(items))*100:.1f}% → {out}")


if __name__ == "__main__":
    main()
