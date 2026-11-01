# -*- coding: utf-8 -*-
"""寒暄基线：给一批 .pt 权重各问一句「你好」，看**几条臂能正常打招呼**。

为什么要单独测寒暄：`docs/dreams.md` 那次问卷里，「你好」只落在
`xlSFv3paraphrase` 一条上（「你好呀，今天过得怎么样？」），其余全是续写。
但那是**顺带看到的**，不是系统测的 —— 不能拿它当结论，也不能进金句表。
这份脚本补的就是「基线置信度」：34 条臂 × 1 句问候，判据机械（三个桶）。

判据（都只看回答本身，不猜意图）：

    greet     开口就是回应问候（你好／您好／嗨／在呢／早上好…），且不是空话
    continue  当成续写接了下一句（有内容，但没有回应问候）
    broken    空／乱码／只有标点

用法：
    python ops/_greet_probe.py --ckpts a.pt,b.pt --out greet.jsonl
    python ops/_greet_probe.py --dir /root/autodl-tmp/_lesson --glob "L*.pt" --device cuda
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import torch

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

GREET_WORDS = ("你好", "您好", "好呀", "在呢", "我在", "嗨", "哈喽", "hello", "hi",
               "早上好", "晚上好", "下午好", "好久不见", "幸会")
_EMPTY = re.compile(r"^[\s\W_]*$")


def load_ckpt(path: str):
    from research.sample import resolve_tokenizer  # noqa: PLC0415
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta") or {}

    #: modern 栈（N336S / 后续 1B）走 GPT500；老栈仍用 models.gpt。
    #: legacy 也是 GPT500（只是 modern=False，带 wpe），别掉进最下面"老 models.gpt"的分支
    if meta.get("arch") in ("modern", "legacy"):
        _wpe = ck["model"].get("wpe.weight")
        _wpe_rows = int(_wpe.shape[0]) if _wpe is not None else 4096
        from research.pretrain500 import GPT500  # noqa: PLC0415
        from research import tok65k  # noqa: PLC0415
        ac = meta["arch_cfg"]
        model = GPT500(vocab=ac["vocab"], d=ac["d"], n_layer=ac["layers"],
                       n_head=ac["heads"], n_kv=ac["kv_heads"], hidden=ac["hidden"],
                       max_seq=_wpe_rows if ac.get('arch') == 'legacy' else 4096,
                       modern=ac.get("arch") != "legacy", tie=ac["tie"])
        model.load_state_dict(ck["model"], strict=False)
        model.eval()
        eos = int((meta.get("posttrain") or {}).get("eos_id") or 1)
        return model, tok65k.load(eos_id=eos), eos

    from models.gpt import GPT, GPTConfig  # noqa: PLC0415
    cfg = ck["config"]
    cfg = GPTConfig(**cfg) if isinstance(cfg, dict) else cfg
    model = GPT(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    bundle = resolve_tokenizer(meta)
    eos = int((meta.get("posttrain") or {}).get("eos_id") or bundle.vocab_size)
    return model, bundle, eos

def gen(model, bundle, eos, prompt: str, n: int, no_repeat: int = 3) -> dict:
    """贪心 + 硬禁 3-gram（只看已生成 token）+ 遇 EOS 停 —— 与所有考卷同一份政策。"""
    dev = next(model.parameters()).device
    ids = bundle.encode(prompt)
    x = torch.tensor([ids], device=dev)
    out, why = [], "full"
    with torch.no_grad():
        for _ in range(n):
            logits = model(x)[0][:, -1, :].float()
            if no_repeat and len(out) >= no_repeat:
                tail = tuple(out[-(no_repeat - 1):])
                for i in range(len(out) - no_repeat + 1):
                    if tuple(out[i:i + no_repeat - 1]) == tail:
                        logits[0, out[i + no_repeat - 1]] = float("-inf")
            nxt = int(logits.argmax(-1))
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device=dev)], dim=1)
            if nxt == eos:
                out.pop()
                why = "eos"
                break
    return {"text": bundle.decode(out), "n_tokens": len(out), "stop_why": why}


def verdict(text: str, why: str = "") -> tuple[str, str]:
    """`(桶, 说明)` —— 桶只有 greet / continue / broken 三种。"""
    from research.reply_quality import is_gibberish  # noqa: PLC0415
    body = (text or "").strip()
    if why == "error":
        return "broken", "生成失败"
    if not body or _EMPTY.match(body):
        return "broken", "空/只有标点"
    bad, r = is_gibberish(body)
    if bad:
        return "broken", r
    low = body.lower()
    if any(w in low for w in GREET_WORDS):
        return "greet", ""
    return "continue", "当了续写"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="")
    ap.add_argument("--dir", default="")
    ap.add_argument("--glob", default="*.pt")
    ap.add_argument("--prompts", default="你好", help="逗号分隔；默认只问一句")
    ap.add_argument("--cap", type=int, default=48)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    paths: list[pathlib.Path] = []
    if a.ckpts:
        paths += [pathlib.Path(p) for p in a.ckpts.split(",") if p.strip()]
    if a.dir:
        paths += sorted(pathlib.Path(a.dir).glob(a.glob))
    prompts = [p for p in a.prompts.split(",") if p.strip()]

    out = pathlib.Path(a.out)
    out.write_text("", encoding="utf-8")
    tally = {"greet": 0, "continue": 0, "broken": 0}
    for path in paths:
        arm = path.stem
        try:
            model, bundle, eos = load_ckpt(str(path))
            if a.device.startswith("cuda"):
                model = model.to(a.device)
        except Exception as exc:                        # noqa: BLE001
            print(f"{arm:24s} 加载失败：{type(exc).__name__}: {exc}", flush=True)
            continue
        for q in prompts:
            prompt = "问：" + q + "\n答："
            try:
                r = gen(model, bundle, eos, prompt, a.cap)
                text, stop = r["text"].strip(), r["stop_why"]
            except Exception as exc:                    # noqa: BLE001
                text, stop = "", "error"
                print(f"  {arm} 生成出错 {type(exc).__name__}", flush=True)
            bucket, note = verdict(text, stop)
            tally[bucket] += 1
            rec = {"arm": arm, "ckpt": str(path), "q": q, "a": text, "n_tokens": r.get("n_tokens", 0),
                   "stop_why": stop, "bucket": bucket, "note": note,
                   "params": model.num_params()}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{arm:24s} {bucket:9s} {stop:5s} {text[:60]!r}", flush=True)
        del model
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    n = sum(tally.values())
    print(f"\n共 {n} 条（{len(prompts)} 句 × {len(paths)} 臂）· greet {tally['greet']} "
          f"· continue {tally['continue']} · broken {tally['broken']} → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
