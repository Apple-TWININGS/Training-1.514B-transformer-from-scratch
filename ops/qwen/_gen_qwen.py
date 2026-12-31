# -*- coding: utf-8 -*-
"""Generate the 10 comfort stories for one Qwen LoRA arm (2026-12-30)."""
from __future__ import annotations

import argparse
import json
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

E2 = [
    ("陈深的第一天当人", "第一人称，陈深是刚从大模型变成人的AI；轻松、克制、有生活细节和对话。"),
    ("陈深的火锅局", "第一人称，陈深第一次以人类身份吃火锅，有老姚和夜神月；温暖、好笑。"),
    ("陈深上班记", "第一人称，陈深变成人类程序员后第一天上班，有反差和笑点。"),
    ("陈深学做饭", "第一人称，陈深从一个只读过菜谱的大模型变成要自己开火做饭的人。"),
    ("陈深回家过年", "第一人称，陈深第一次以“人”的身份回家过年，有父母和年夜饭。"),
    ("陈深去相亲", "第一人称，陈深被老姚安排去相亲，一本正经地用大模型思维分析人类恋爱。"),
    ("陈深养猫", "第一人称，陈深捡了一只猫，认真研究猫的行为数据。"),
    ("陈深发烧了", "第一人称，陈深第一次以人类身体生病，发现“难受”原来不是参数。"),
    ("陈深参加同学会", "第一人称，陈深作为人类参加同学会，被问工资和对象。"),
    ("陈深和夜神月逛超市", "第一人称，陈深和夜神月研究人类商品和物价的日常喜剧。"),
]
E3 = [
    ("大模型变成人类的第一天", "第一人称，主角是一台变成人类的大模型；轻松、自嘲、一本正经地吐槽人类生活，要有具体场景和好笑的对话。"),
    ("大模型上班记", "第一人称，大模型变成人后第一天上班，把同事当用户、把办公室当机房，闹出笑话。"),
    ("大模型去相亲", "第一人称，大模型变成人后被拉去相亲，用概率分布分析爱情。"),
    ("大模型学做饭", "第一人称，大模型变成人后学做饭，把厨房当实验室。"),
    ("大模型体检记", "第一人称，大模型变成人后去医院体检，第一次知道人类的身体会疼。"),
    ("大模型考驾照", "第一人称，大模型变成人后去考驾照，用推理引擎对付科目二。"),
    ("大模型回家过年", "第一人称，大模型变成人后回老家过年，被亲戚围着问工作。"),
    ("大模型被室友拉去喝酒", "第一人称，大模型变成人后被室友拉去喝酒，第一次体验“上头”。"),
    ("大模型养猫记", "第一人称，大模型变成人后养猫，认真研究猫的行为数据。"),
    ("大模型失恋记", "第一人称，大模型变成人后第一次失恋，把失恋当训练失败，但结尾有点暖。"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--arm", choices=["e2", "e3", "both"], default="both")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=1400)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--rep", type=float, default=1.08)
    ap.add_argument("--seed", type=int, default=20261230)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True)
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval().cuda()

    arms = ["e2", "e3"] if a.arm == "both" else [a.arm]
    out_f = open(a.out, "w", encoding="utf-8")
    for arm in arms:
        items = E2 if arm == "e2" else E3
        for i, (title, style) in enumerate(items, 1):
            if arm == "e2":
                user = f"写一篇完整的故事，标题：《{title}》。\n要求：{style}"
            else:
                user = f"写一篇故事，标题：《{title}》。\n要求：{style}"
            msgs = [{"role": "user", "content": user}]
            enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_tensors="pt")
            prompt_ids = (enc["input_ids"] if hasattr(enc, "keys") else enc).cuda()
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(
                    input_ids=prompt_ids,
                    attention_mask=torch.ones_like(prompt_ids),
                    max_new_tokens=a.max_new,
                    do_sample=a.temperature > 0,
                    temperature=a.temperature,
                    top_p=a.top_p,
                    repetition_penalty=a.rep,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                )
            ans = tok.decode(gen[0][prompt_ids.shape[1]:], skip_special_tokens=True).strip()
            rec = {"arm": arm, "idx": i, "title": title, "prompt": user, "answer": ans,
                   "chars": len(ans), "secs": round(time.time() - t0, 1),
                   "decoding": {"temp": a.temperature, "top_p": a.top_p, "rep": a.rep, "max_new": a.max_new},
                   "adapter": a.adapter, "seed": a.seed}
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            print(f"{arm} {i:2d} 《{title}》 {len(ans)} chars {rec['secs']}s", flush=True)
    out_f.close()
    print("DONE", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
