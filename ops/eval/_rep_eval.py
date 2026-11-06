# -*- coding: utf-8 -*-
"""训练中途的复读率体检（模型侧）。

设计约束
--------
1. **不能干扰训练**：显存设硬上限（默认 6 GB），bf16 权重；两张卡各有 ~14 GB 余量。
   若设 `--device cpu` 则完全不碰显卡（慢约 12 倍）。
2. **可跨检查点比较**：提示词、解码参数、seed 全部固定在脚本里，不许改。
3. **读 latest.pt 不阻塞训练**：`mmap=True` + 训练器是原子写（.tmp → os.replace），
   旧 inode 在读完前一直有效。

指标
----
rep_k         = 1 - 不同 k-gram / 总 k-gram（越低越好）
最长周期 p    = 最长的 token[i] == token[i-p] 连续长度
最长重复子串  = 任意连续片段重复出现的最大长度（自重复/复读机检测）
复述率 echo   = 输出里与提示词最长公共后缀 的比例（2% 阶段模型常直接抄提示）
finished_eos  = 是否正常以 EOS 收尾（0 token 输出 = 生成崩掉）

用法
  python ops/eval/_rep_eval.py --step 25000
  python ops/eval/_rep_eval.py --device cpu --max-new 32      # 完全不用显卡
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/root/repo")   #: 脚本在 ops/eval/ 下，sys.path[0] 是它自己，不是 /root/repo

CKPT = pathlib.Path("/root/autodl-tmp/ckpt_31b_v2/latest.pt")
OUTDIR = pathlib.Path("/root/_rep_eval")
EOS = 1

#: 固定提示词组（**跨检查点不许改**）。覆盖：中文问答/业务/代码/数学/续写/英文
PROMPTS = [
    ("中文问答", "问：什么是内部审计？\n答："),
    ("中文问答", "问：不锈钢冶炼的主要工序有哪些？\n答："),
    ("中文问答", "问：请解释什么是红土镍矿。\n答："),
    ("业务", "问：内部控制与内部审计有什么区别？\n答："),
    ("业务", "问：采购比价应该注意哪些风险？\n答："),
    ("业务", "问：安全生产责任制包括哪些内容？\n答："),
    ("代码", "写一个 Python 函数，返回列表里的最大值：\n```python\n"),
    ("代码", "解释下面这行 SQL 的作用：SELECT COUNT(*) FROM orders;\n答："),
    ("数学", "问：一个数的 3 倍加 5 等于 20，这个数是多少？\n答："),
    ("数学", "计算 17 × 24 = \n答："),
    ("续写", "人工智能的发展经历了几个阶段。"),
    ("英文", "Question: What is machine learning?\nAnswer:"),
]


def load_model(device: str, cap_gb: float):
    from research.pretrain500 import GPT500, wrap_cached

    t0 = time.time()
    ck = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    step = int(ck.get("step", -1))
    arch = ck["arch"]
    vocab = ck["vocab"]
    sd = ck["model"]
    if any(k.startswith(("module.", "_orig_mod.")) for k in sd):
        def strip(k):
            while True:
                for p in ("module.", "_orig_mod."):
                    if k.startswith(p):
                        k = k[len(p):]
                        break
                else:
                    return k
        sd = {strip(k): v for k, v in sd.items()}
    model = GPT500(vocab=vocab, modern=True, tie=True, **arch)
    model.load_state_dict(sd, strict=True)
    model.eval()
    if device == "cuda" and torch.cuda.is_available():
        #: 用 **fp32** 而不是 bf16：与 checkpoint 数值一致，跨检查点比较才干净。
        #: 1.5B fp32 = 6.05 GB；两张卡各余 ~14 GB，上限设 10 GB 留足余量。
        torch.cuda.set_per_process_memory_fraction(min(0.99, cap_gb / 81.92))
        model = model.to(device="cuda")
    else:
        device = "cpu"
    m = wrap_cached(model)
    print("模型载入 %.1fs · step %d · arch %s · device %s"
          % (time.time() - t0, step, arch, device), flush=True)
    return m, step, vocab, device


@torch.no_grad()
def generate(m, ids, max_new, vocab, device, rep_penalty=1.0, ban3=False):
    """返回 (新 token 列表, 是否以 EOS 收尾)。ids 为 prompt 的 token 列表。"""
    cur = torch.tensor([ids], dtype=torch.long, device=device)
    logits, past = m(cur, None)
    out = []
    for _ in range(max_new):
        lg = logits[0, -1].float().clone()
        if rep_penalty > 1.0 and out:
            for t in set(out):
                lg[t] = lg[t] / rep_penalty if lg[t] > 0 else lg[t] * rep_penalty
        if ban3 and len(out) >= 2:
            grams = {}
            for i in range(len(out) - 2):
                grams.setdefault((out[i], out[i + 1]), set()).add(out[i + 2])
            nxt = grams.get((out[-2], out[-1]))
            if nxt:
                for t in nxt:
                    lg[t] = -1e9
        nxt = int(torch.argmax(lg).item())
        if nxt == EOS:
            return out, True
        out.append(nxt)
        nx = torch.tensor([[nxt]], dtype=torch.long, device=device)
        logits, past = m(nx, past)
    return out, False


def rep_metrics(ids):
    n = len(ids)
    if n == 0:
        return {"rep2": 0.0, "rep3": 0.0, "rep4": 0.0, "period2": 0, "period3": 0,
                "max_repeat": 0}
    a = np.asarray(ids, dtype=np.int64)
    out = {}
    for k in (2, 3, 4):
        if n < k:
            out["rep%d" % k] = 0.0
            continue
        v = np.lib.stride_tricks.sliding_window_view(a, k)
        out["rep%d" % k] = 1.0 - np.unique(v, axis=0).shape[0] / v.shape[0]

    def longest_period(p):
        if n <= p:
            return 0
        eq = (a[p:] == a[:-p])
        best = run = 0
        for e in eq:
            run = run + 1 if e else 0
            best = max(best, run)
        return best + 1 if best else 0

    out["period2"] = longest_period(2)
    out["period3"] = longest_period(3)
    #: 最长重复子串（O(n^2) 但 n<=64，够用）
    best = 0
    for i in range(n):
        for j in range(i + 1, n):
            k = 0
            while j + k < n and a[i + k] == a[j + k]:
                k += 1
            best = max(best, k)
    out["max_repeat"] = best
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cap-gb", type=float, default=6.0)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    tk = __import__("tokenizers").Tokenizer.from_file("/root/autodl-tmp/tok65k/tokenizer.json")
    m, step, vocab, device = load_model(a.device, a.cap_gb)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    tag = a.tag or ("step_%07d" % step)
    rows = []
    t0 = time.time()
    for i, (dim, prompt) in enumerate(PROMPTS):
        ids = tk.encode(prompt).ids
        ids = ids[-1024:]
        for mode, rp, b3 in (("greedy", 1.0, False), ("sampled", 1.15, True)):
            torch.manual_seed(a.seed + i)
            new, fin = generate(m, ids, a.max_new, vocab, device, rp, b3)
            txt = tk.decode(new) if new else ""
            met = rep_metrics(new)
            echo = 0.0
            if new:
                s = tk.encode(prompt + txt).ids
                j = 0
                while j < min(len(ids), len(s)) and ids[len(ids) - 1 - j] == s[len(s) - 1 - j]:
                    j += 1
                echo = j / max(1, len(new))
            rows.append(dict(dim=dim, mode=mode, n=len(new), eos=fin,
                             rep2=met["rep2"], rep3=met["rep3"], rep4=met["rep4"],
                             period2=met["period2"], period3=met["period3"],
                             max_repeat=met["max_repeat"], echo=round(echo, 3),
                             text=txt[:160].replace("\n", " ⏎ ")))

    path = OUTDIR / (tag + ".json")
    path.write_text(json.dumps({"step": step, "device": device,
                                "max_new": a.max_new, "seed": a.seed,
                                "rows": rows}, ensure_ascii=False, indent=1),
                    encoding="utf-8")

    print("\n=== step %d · device %s · max_new %d · %.1fs ==="
          % (step, device, a.max_new, time.time() - t0))
    print("  %-8s %-8s %4s %5s %7s %7s %7s %6s %6s %8s"
          % ("dim", "mode", "n", "eos", "rep2", "rep3", "rep4", "per2", "per3", "maxrep"))
    for r in rows:
        print("  %-8s %-8s %4d %5s %6.1f%% %6.1f%% %6.1f%% %6d %6d %8d"
              % (r["dim"], r["mode"], r["n"], "Y" if r["eos"] else "n",
                 100 * r["rep2"], 100 * r["rep3"], 100 * r["rep4"],
                 r["period2"], r["period3"], r["max_repeat"]))
    agg = {}
    for mode in ("greedy", "sampled"):
        v = [r for r in rows if r["mode"] == mode]
        agg[mode] = {k: float(np.mean([r[k] for r in v]))
                     for k in ("rep3", "rep4", "max_repeat", "echo")}
        agg[mode]["eos_rate"] = float(np.mean([1 if r["eos"] else 0 for r in v]))
        agg[mode]["mean_len"] = float(np.mean([r["n"] for r in v]))
    print("\n  汇总 greedy : rep3 %.1f%% · maxrep %.1f · echo %.2f · eos %.0f%% · len %.1f"
          % (100 * agg["greedy"]["rep3"], agg["greedy"]["max_repeat"],
             agg["greedy"]["echo"], 100 * agg["greedy"]["eos_rate"],
             agg["greedy"]["mean_len"]))
    print("  汇总 sampled: rep3 %.1f%% · maxrep %.1f · echo %.2f · eos %.0f%% · len %.1f"
          % (100 * agg["sampled"]["rep3"], agg["sampled"]["max_repeat"],
             agg["sampled"]["echo"], 100 * agg["sampled"]["eos_rate"],
             agg["sampled"]["mean_len"]))
    path.write_text(json.dumps({"step": step, "device": device, "max_new": a.max_new,
                                "seed": a.seed, "agg": agg, "rows": rows},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print("写出 %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
