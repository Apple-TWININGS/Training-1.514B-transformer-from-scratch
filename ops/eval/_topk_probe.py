# -*- coding: utf-8 -*-
"""决定性小实验：基座对「寒暄/闲聊」这类开头的 top-k 下一 token 里，到底有没有"人话"。

为什么值得跑：
  chat37 里 v8.9 把「你好」答成「谢谢你哦」、把「在吗」答成「你为什么在客厅」。
  两种解释必须分开：
    A. 基座分布里有人话，只是排序低 → SFT 加数据/加权重**能救**；
    B. 基座前 50 名全是"法条/考试体" → SFT 只是在残废分布上贴皮，**救不了**，
       必须改预训练 decay 配比（或在 SFT 里做 rejection-sampling / DPO）。
  这个脚本一次前向就能分辨 A 和 B，成本可以忽略。

用法：
  python _topk_probe.py --ckpt /root/autodl-tmp/ckpt1p5/base80p.pt --out /root/autodl-tmp/eval/topk_base80p.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from tokenizers import Tokenizer

ROOT = pathlib.Path("/root/repo")
if not (ROOT / "research").is_dir():
    ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ops" / "eval"))
from _sanity30_run import build  # noqa: E402  复用它的前缀剥离/结构推断

TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"

PROMPTS = [
    ("你好", "寒暄"),
    ("在吗", "寒暄"),
    ("早上好", "寒暄"),
    ("我是谁", "自我认知"),
    ("我有点累", "情绪"),
    ("今天天气不错", "闲聊"),
    ("给我讲个笑话", "闲聊"),
    ("谢谢", "寒暄"),
    ("再见", "寒暄"),
    ("晚饭吃什么好", "生活"),
]

# 人话/助手体的粗筛词表：命中的 token 说明「基座本来就会接话」
HUMAN = ("你好", "您好", "在", "谢谢", "哈哈", "嗯", "怎么", "有", "是", "我",
         "什么", "可以", "当然", "你好呀", "嗨")
EXAM = ("答", "答案", "题", "《", "第", "规定", "根据", "如下", "解", "综上所述",
        "选项", "法律", "条例", "（", "-")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()

    tok = Tokenizer.from_file(TOK)
    model = build(a.ckpt)
    dev = next(model.parameters()).device

    rows = []
    for text, kind in PROMPTS:
        ids = tok.encode(text).ids
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            logits = model(x)[:, -1, :].float()
        p = torch.softmax(logits, dim=-1)[0]
        top = torch.topk(p, a.k).indices.tolist()
        items = []
        for t in top:
            s = tok.decode([t])
            items.append({"id": t, "tok": s, "p": round(float(p[t]), 5),
                          "human": any(h in s for h in HUMAN),
                          "exam": any(e in s for e in EXAM)})
        human_mass = sum(i["p"] for i in items if i["human"])
        exam_mass = sum(i["p"] for i in items if i["exam"])
        rows.append({"q": text, "kind": kind, "n_prompt_tok": len(ids),
                     "top": items,
                     "human_mass_topk": round(human_mass, 4),
                     "exam_mass_topk": round(exam_mass, 4),
                     "top1": items[0]["tok"]})
        print("[%s] %s → top1=%r 人话质量=%.3f 考试体质量=%.3f" % (
            kind, text, items[0]["tok"], human_mass, exam_mass))

    n_human_first = sum(1 for r in rows if r["human_mass_topk"] > r["exam_mass_topk"])
    out = {"ckpt": a.ckpt, "k": a.k, "rows": rows,
           "n_prompt": len(rows), "n_human_dominant": n_human_first}
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    print("\n结论：%d/%d 个 prompt 的 top-%d 里人话质量 > 考试体质量"
          % (n_human_first, len(rows), a.k))
    print("→ 若明显偏少，说明基座分布里没有「接话」这件事，SFT 救不回来。")
    print("out:", a.out)


if __name__ == "__main__":
    main()
