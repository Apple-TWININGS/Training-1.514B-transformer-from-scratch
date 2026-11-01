"""把「硬禁 3-gram 能救活退化」这一刀推广到 pilot-l 六个臂（纯 CPU）。

`make_it_talk.py` 只在 char 臂上验证了「贪心+禁3gram = 10/10、贪心+惩罚 = 0/10」。
这里问的是**它是不是普适的**：六个臂（byte / bpe-4000/8000/16000/32000 / char）
在**同一份提示词、同一套解码政策**下各能成句几条。

为什么值得单独跑：如果只有 char 臂能被救活，那「禁 n-gram」就只是一个针对 char 的
trick；如果六个臂都被救活，那说明**退化是小模型的通用解码现象，与分词粒度无关** ——
这是 §5.5「等 token 预算 ≠ 等文本」之外的另一条定性结论。

用法：python talk_all_arms.py <ckpt名> <输出json>   （每个臂一个进程，便于并行）
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, r"D:\my_projects\_dsh_gpu")

from make_it_talk import PROMPTS, decode, judge, trim  # noqa: E402
from research.sample import load_checkpoint, resolve_tokenizer  # noqa: E402

CKPT_DIR = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\checkpoints\runs")

# 四档：贪心对照 + 贪心禁3gram + 两个带温度的禁4gram。贪心那档是「n-gram 阻塞是杠杆」的对照组。
CONFIGS = [
    ("贪心",              1.0, None, None, 1.15, 0, True),
    ("贪心+禁3gram",       1.0, None, None, 1.15, 3, True),
    ("T0.3+禁4gram",      0.3, 200, 0.90, 1.10, 4, False),
    ("T0.8+禁4gram",      0.8, 200, 0.95, 1.15, 4, False),
]
N_TOKENS = 64
SAMPLES_PER = 2


def main(name: str, out_path: str) -> int:
    t0 = time.time()
    # ⚠️ 名字不带扩展名时补 `.pt`：第一次跑就是漏了它，三个并行作业一秒全退
    #    （`FileNotFoundError: …\runs\1bd80d0fcddfc8ba`），白起三个进程。
    ckpt = CKPT_DIR / (name if name.endswith(".pt") else f"{name}.pt")
    model, meta = load_checkpoint(ckpt)
    bundle = resolve_tokenizer(meta)
    rows = []
    for pidx, prompt in enumerate(PROMPTS):
        pids = bundle.encode(prompt)
        for label, temp, tk, tp, rp, nrn, greedy in CONFIGS:
            for s in range(SAMPLES_PER):
                torch.manual_seed(1000 * pidx + 10 * s + int(temp * 10))
                gen_ids, banned = decode(model, pids, N_TOKENS, temperature=temp, top_k=tk,
                                          top_p=tp, repeat_penalty=rp,
                                          no_repeat_ngram=nrn, greedy=greedy)
                full = prompt + bundle.decode(gen_ids)
                trimmed = trim(full)
                rows.append({"arm": meta.get("variant"), "ckpt": name,
                             "val_bpb": meta.get("val_bpb"),
                             "config": label, "no_repeat_ngram": nrn,
                             "temperature": temp, "sample": s,
                             "prompt": prompt, "text_full": full,
                             "text_trimmed": trimmed,
                             "judge": judge(trimmed), "banned_hits": banned})
    by_cfg: dict[str, list[int]] = {}
    for r in rows:
        by_cfg.setdefault(r["config"], []).append(int(r["judge"]["sentence_ok"]))
    pathlib.Path(out_path).write_text(
        json.dumps({"ckpt": name, "meta": meta, "rows": rows,
                    "by_config": {k: [sum(v), len(v)] for k, v in by_cfg.items()},
                    "seconds": round(time.time() - t0, 1)}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    # 末行打印一行机器可读摘要，便于父进程汇总（不走 locale）
    print(f"ARM {meta.get('variant')} bpb={meta.get('val_bpb')} " +
          " ".join(f"{k}={sum(v)}/{len(v)}" for k, v in by_cfg.items()) +
          f" secs={round(time.time()-t0,1)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
