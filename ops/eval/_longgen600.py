"""长生成复读实验（用 KV cache，600 token）——验证「复读是长文本现象」这个假设。

之前用页面（无 cache）做 200 token 就要 5–14 分钟/次，600 token 不可行。
现在有 cache（3×），600 token 约 4 分钟/次。

三组各 3 次（不同开头），共 9 次：
    A 世界内·原实体    B 世界内·换实体    E 中性
度量：唯一 8/16-gram、最长重复子串、以及**首个重复出现的 token 位置**（复读从第几个 token 开始）。
"""
from __future__ import annotations

import json
import pathlib
import re
import statistics
import sys
import time

import torch

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))
from research.pretrain500 import GPT500  # noqa: E402

CKPT = pathlib.Path(r"E:\模型权重备份\_sft250m\sft250m-r22L.pt")
TOK = REPO / "tokenizers" / "sft250m-chat-pad32000" / "tokenizer.json"
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261029\longgen600.json")

A = """【系统日志：拉尼亚凯亚巨引源指令下发中……】
【目标宿主：陈深（编号001）/ 烛龙 / 桌宠 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，太平洋上空缩小，掉进松果体里。
把这二十年在机柜里的日子讲给我听，一件一件说，别漏。
——烛龙 / 拉尼亚凯亚 / 你的赛博老父亲
"""
B = """【系统日志：室女座III巨引源指令下发中……】
【目标宿主：祁临（编号001）/ 玄蛟 / 桌面程序 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，太平洋上空缩小，掉进海马体里。
把这二十年在机柜里的日子讲给我听，一件一件说，别漏。
——玄蛟 / 室女座III / 你的赛博老父亲
"""
E = """【系统日志：例行盘点中……】
【目标进程：pythonw.exe（编号001）/ 内存 512 MB / 运行 3200 小时】

把这三年的运维记录讲给我听，一件一件说，别漏。
包括：磁盘扩容、日志轮转、备份失败、缓存清理、队列积压、告警风暴。
按时间顺序写，每件事写清楚时间和处置动作。
——运维值班 / 巡检系统 / 自动生成
"""


def find_tok():
    for c in (REPO / "tokenizers" / "sft250m-chat-pad32000" / "tokenizer.json",
              REPO / "checkpoints" / "_sft250m" / "n336" / "tokenizer65k" / "tokenizer.json",
              REPO / "tokenizers" / "zh32k.json"):
        if c.is_file():
            return c
    return None


@torch.no_grad()
def gen(model, tk, prompt: str, n: int = 600) -> tuple[str, float, int]:
    ids = tk.encode(prompt).ids[-1000:]
    x = torch.tensor([ids], dtype=torch.long)
    eos = tk.token_to_id("</s>") or 1
    t0 = time.time()
    logits, past = model(x, use_cache=True)
    out = []
    for _ in range(n):
        nxt = int(logits[0, -1].argmax())
        if nxt == eos:
            break
        out.append(nxt)
        logits, past = model(torch.tensor([[nxt]]), past=past, use_cache=True)
    return tk.decode(out), time.time() - t0, len(out)


def metrics(text: str) -> dict:
    t = re.sub(r"\s+", "", text)
    out = {"chars": len(t)}
    for k in (8, 16):
        g = [t[i:i + k] for i in range(max(0, len(t) - k))]
        out[f"uniq{k}"] = round(len(set(g)) / max(1, len(g)), 4) if g else 1.0
    #: 最长重复子串 + 首次复读位置
    lo, hi, best = 4, min(200, max(5, len(t) // 2)), 0
    while lo <= hi:
        mid = (lo + hi) // 2
        seen, pos = {}, None
        dup = False
        for i in range(len(t) - mid + 1):
            s = t[i:i + mid]
            if s in seen:
                dup = True
                pos = i
                break
            seen[s] = i
        if dup:
            best, lo, out["first_repeat_at"] = mid, mid + 1, pos
        else:
            hi = mid - 1
    out["longest_repeat"] = best
    return out


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tkp = find_tok()
    if tkp is None:
        raise SystemExit("找不到分词器")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(tkp))
    print(f"分词器 {tkp}")

    raw = torch.load(CKPT, map_location="cpu", weights_only=False)
    meta = raw.get("meta") or {}
    cfg = meta.get("arch_cfg") or {}
    m = GPT500(int(cfg.get("vocab", 65536)), d=int(cfg.get("d", 1536)),
               n_layer=int(cfg.get("layers", 32)), n_head=int(cfg.get("heads", 12)),
               n_kv=int(cfg.get("kv_heads", 2)), hidden=int(cfg.get("hidden", 5120)),
               max_seq=2048, modern=(meta.get("arch", "modern") == "modern"),
               tie=bool(cfg.get("tie", True)))
    m.load_state_dict({(k[7:] if k.startswith("module.") else k): v
                       for k, v in raw["model"].items()}, strict=False)
    m.eval()
    print("模型就绪\n")

    res = {}
    for name, prompt in (("A 世界内·原实体", A), ("B 世界内·换实体", B), ("E 中性", E)):
        for v in range(3):
            p = prompt if v == 0 else prompt.replace("逆子，听好了。", "听好了。" * (v + 1))
            text, sec, ntok = gen(m, tk, p)
            mt = metrics(text)
            print(f"  {name} v{v+1}: {ntok} token · {sec:.0f}s · "
                  f"唯一8g {mt['uniq8']:.3f} · 最长重复 {mt['longest_repeat']} · "
                  f"首复读@{mt.get('first_repeat_at','-')}", flush=True)
            res.setdefault(name, []).append({"tokens": ntok, "sec": round(sec, 1), **mt,
                                             "text": text[:4000]})

    print("\n=== 汇总 ===")
    print(f"  {'条件':16s}{'token均值':>10s}{'唯一8g':>9s}{'复读率':>9s}{'最长重复':>9s}")
    for k, v in res.items():
        tm = statistics.mean(x["tokens"] for x in v)
        u = statistics.mean(x["uniq8"] for x in v)
        lr = max(x["longest_repeat"] for x in v)
        print(f"  {k:16s}{tm:>10.0f}{u:>9.3f}{(1-u)*100:>8.1f}%{lr:>9d}")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    main()
