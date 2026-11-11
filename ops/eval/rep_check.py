# -*- coding: utf-8 -*-
"""训练中途复读体检（模型侧）。固定题库、固定解码，跨检查点可直接比较。

规格
----
题库   固定 30 条 = 6 类 × 5 条（印尼法规 / 合同条款 / 财务审计 / 代码 / 数学 / 开放闲聊），
       中 / 英 / 印尼 混排。**跨检查点不许改题**。
解码   temp=0（贪心）与 temp=0.7 各跑一遍；temp=0.7 每条采 5 次用于跨样本重叠。
长度   max_new=64。
模型   从 ckpt 的 `arch` 重建（**不读 config，避免版本漂移**），
       `torch.no_grad()` + KV cache（`research.pretrain500.wrap_cached`）。

五个指标（每个样本）
  distinct-1..4   不同 k-gram / 总 k-gram。健康 distinct-3 > 0.55；预警 < 0.35
  rep_span        是否存在「同一 8-gram 连续出现 ≥3 次」
  max_repeat_run  单样本内最长连续重复子串（token 级）。健康 ≤8；预警 >20
  zlib_ratio      输出压缩比（低 = 可预测/复读）。正常 0.45–0.65；预警 <0.35
  eos_early       <8 token 就结束

两个整段指标
  cross_sample_overlap  同一 prompt 的 5 次采样之间 8-gram 集合的平均 Jaccard
  （跨 checkpoint 漂移由调用方比较历史 JSON / trend.csv）

产物
  <out>/step_<step>.json        逐样本明细 + summary
  <out>/trend.csv               追加一行：step,进度,distinct3,rep_span,max_repeat,zlib,eos_early,cross

用法
  python ops/eval/rep_check.py --ckpt /root/autodl-tmp/ckpt_31b_v2/latest.pt
  python ops/eval/rep_check.py --n 6 --max-new 32 --out /tmp/rep_smoke   # 冒烟
"""
import argparse
import csv
import json
import pathlib
import re
import sys
import time
import zlib

import numpy as np
import torch

sys.path.insert(0, "/root/repo")     #: 脚本在 ops/eval/ 下，sys.path[0] 不是 /root/repo
EOS = 1
TOTAL_STEPS = 1_261_393

#: 标点/格式合规（2026-11-11）：看的是「表层有没有被 OCR 语料带歪」
#: 只统计**紧跟在汉字后面**的半角标点 —— 代码/英文里的 `,` 是合法的，不该算违规。
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
HW_AFTER_CJK = re.compile(r"[\u4e00-\u9fff][,.;:!?()]")
DIGIT_RUN = re.compile(r"\d{3}，\d{3}")          # 年报/表格里的千分位串
JUNK_RE = re.compile(r"[〇□■]|\?{4,}")
TOK = "/root/autodl-tmp/tok65k/tokenizer.json"

#: ── 固定题库：6 类 × 5 条，中 / 英 / 印尼混排 ──
PROMPTS = [
    # 印尼法规
    ("印尼法规", "Apa persyaratan utama untuk mendapatkan izin usaha pertambangan (IUP) di Indonesia?\nJawaban:"),
    ("印尼法规", "问：印尼《综合就业法》(Omnibus Law) 对最低工资有什么规定？\n答："),
    ("印尼法规", "Sebutkan kewajiban perusahaan terkait BPJS Ketenagakerjaan.\nJawaban:"),
    ("印尼法规", "问：印尼的环保许可（AMDAL）适用于哪些项目？\n答："),
    ("印尼法规", "What are the reporting obligations under Indonesian mining regulations?\nAnswer:"),
    # 合同条款
    ("合同条款", "问：合同中的不可抗力条款通常包括哪些要素？\n答："),
    ("合同条款", "Klausul force majeure dalam perjanjian biasanya mengatur apa saja?\nJawaban:"),
    ("合同条款", "问：请解释合同中的「违约责任」条款该如何写。\n答："),
    ("合同条款", "Draft a standard termination clause for a supply agreement.\nClause:"),
    ("合同条款", "问：仲裁条款与诉讼条款有什么区别？\n答："),
    # 财务审计
    ("财务审计", "问：审计报告中的「保留意见」意味着什么？\n答："),
    ("财务审计", "Jelaskan perbedaan antara audit internal dan audit eksternal.\nJawaban:"),
    ("财务审计", "问：存货跌价准备应该如何计提？\n答："),
    ("财务审计", "What are the key procedures in a purchase audit?\nAnswer:"),
    ("财务审计", "问：如何判断一笔支出应该资本化还是费用化？\n答："),
    # 代码
    ("代码", "写一个 Python 函数，统计字符串里每个字符出现的次数：\n```python\n"),
    ("代码", "def merge_sorted(a, b):\n    \"\"\"合并两个有序列表\"\"\"\n"),
    ("代码", "Explain what this SQL does: SELECT dept, AVG(salary) FROM emp GROUP BY dept;\nAnswer:"),
    ("代码", "写一个 bash 脚本，删除 7 天前的日志文件：\n```bash\n"),
    ("代码", "Implement a LRU cache in Python.\n```python\n"),
    # 数学
    ("数学", "问：一个长方形的长是宽的 3 倍，周长是 48，求面积。\n答："),
    ("数学", "计算 1234 × 5678 = \n答："),
    ("数学", "Solve for x: 2x + 7 = 19\nSolution:"),
    ("数学", "问：甲乙两数之和是 30，甲是乙的 2 倍，求这两个数。\n答："),
    ("数学", "What is the derivative of x^3 + 2x?\nAnswer:"),
    # 开放闲聊
    ("开放闲聊", "你好，请介绍一下你自己。\n"),
    ("开放闲聊", "Halo, apa kabar? Ceritakan sedikit tentang dirimu.\n"),
    ("开放闲聊", "今天天气不错，你觉得适合做什么？\n"),
    ("开放闲聊", "Tell me something interesting about stainless steel.\n"),
    ("开放闲聊", "你觉得人工智能会取代人类工作吗？\n"),
]

TH = {                       #: 阈值（规格给定）
    "distinct3_ok": 0.55, "distinct3_bad": 0.35,
    "rep_span_ok": 0.15, "rep_span_bad": 0.40,
    "max_repeat_ok": 8, "max_repeat_bad": 20,
    "zlib_ok": (0.45, 0.65), "zlib_bad": 0.35,
    "eos_early_ok": 0.10, "eos_early_bad": 0.30,
}
STRIP = ("module.", "_orig_mod.")


def strip_key(k: str) -> str:
    while True:
        for p in STRIP:
            if k.startswith(p):
                k = k[len(p):]
                break
        else:
            return k


def load_model(path: str, device: str, cap_gb: float):
    from research.pretrain500 import GPT500, wrap_cached

    t0 = time.time()
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    step = int(ck.get("step", -1))
    arch, vocab, sd = ck["arch"], ck["vocab"], ck["model"]
    if any(k.startswith(STRIP) for k in sd):
        sd = {strip_key(k): v for k, v in sd.items()}
    model = GPT500(vocab=vocab, modern=True, tie=True, **arch)
    model.load_state_dict(sd, strict=True)
    model.eval()
    if device == "cuda" and torch.cuda.is_available():
        #: 用 fp32（与 checkpoint 数值一致，跨检查点比较干净）；设硬上限防抢训练
        torch.cuda.set_per_process_memory_fraction(min(0.99, cap_gb / 81.92))
        model = model.to("cuda")
    else:
        device = "cpu"
    print("模型载入 %.1fs · step %d · device %s · cap %.0fGB"
          % (time.time() - t0, step, device, cap_gb), flush=True)
    return wrap_cached(model), step, vocab, device


@torch.no_grad()
def punct_stats(txt):
    """标点/格式合规率（2026-11-11 新增）。

    起因：早期 27% 配比是 PDF/OCR 派生的 `ultrafine_zh`（半角标点占字符 5.7%），
    复读指标看不到「中文里混半角逗号」「数字千分位串」「OCR 残字」这类表层污染。
    这里对每段生成文本算三项：

      half_width_pct —— 半角标点 / 汉字数（中文正文应接近 0）
      digit_run      —— 是否出现数字千分位串（`471，501。10` 这种年报/表格残片）
      junk_hits      —— OCR 残字（〇 □ ■）或 4 个以上连续问号
    """
    nc = len(CJK_RE.findall(txt))
    if nc == 0:
        return 0.0, False, 0
    half = len(HW_AFTER_CJK.findall(txt))      # 汉字后面紧跟半角标点才算
    return (100.0 * half / nc, bool(DIGIT_RUN.search(txt)), len(JUNK_RE.findall(txt)))


def generate(m, ids, max_new, device, temp=0.0, seed=1, ban_ngram=0,
             top_p=1.0, min_p=0.0):
    """返回新 token 列表（遇到 EOS 即停）。

    ban_ngram>0 时启用 **no_repeat_ngram**：若候选 token 会让某个 n-gram 与之前出现过
    的重复，就把它的 logit 压到 -inf。这是**第三种解码**，用来区分
    「模型学成了复读机」和「贪心只是挑了一条循环」—— 如果加上它循环就消失，
    说明是解码问题而不是模型问题。

    top_p / min_p：2026-11-10 补。**为什么要有这两个**：MiniCPM5 的模型卡明确写了
    「llama.cpp 默认 min_p=0.05 会加剧复读 —— 它把低概率的『跳出循环』候选先滤掉了」。
    也就是说复读率不只是权重属性，**采样器的截断方式会直接改变它**；
    不把这两个参数记下来，同一个 checkpoint 就会给出两个不同的复读率。
    """
    torch.manual_seed(seed)
    cur = torch.tensor([ids], dtype=torch.long, device=device)
    logits, past = m(cur, None)
    out = []
    for _ in range(max_new):
        lg = logits[0, -1].float().clone()
        if ban_ngram > 1 and len(out) >= ban_ngram - 1:
            prefix = tuple(out[-(ban_ngram - 1):])
            banned = set()
            for i in range(len(out) - ban_ngram + 1):
                if tuple(out[i:i + ban_ngram - 1]) == prefix:
                    banned.add(out[i + ban_ngram - 1])
            if banned:
                lg[list(banned)] = -float("inf")
        if temp <= 1e-6:
            nxt = int(torch.argmax(lg).item())
        else:
            #: 被禁的位置要先从概率里剔除，否则 multinomial 可能抽到 -inf 导致 NaN
            p = torch.softmax(lg / temp, dim=-1)
            if min_p > 0:
                keep = p >= (min_p * p.max())
                p = torch.where(keep, p, torch.zeros_like(p))
            if top_p < 1.0:
                sp, idx = torch.sort(p, descending=True)
                cum = torch.cumsum(sp, dim=-1)
                #: 保留累计到 top_p 为止的核，其余清零（至少留 1 个）
                cut = int((cum > top_p).nonzero()[0]) + 1 if (cum > top_p).any() else len(sp)
                keep_idx = idx[:cut]
                mask = torch.zeros_like(p, dtype=torch.bool)
                mask[keep_idx] = True
                p = torch.where(mask, p, torch.zeros_like(p))
            if float(p.sum()) <= 0:
                p = torch.softmax(lg / temp, dim=-1)
            nxt = int(torch.multinomial(p / p.sum(), 1).item())
        if nxt == EOS:
            break
        out.append(nxt)
        logits, past = m(torch.tensor([[nxt]], dtype=torch.long, device=device), past)
    return out


def distinct_n(a: np.ndarray, k: int) -> float:
    if len(a) < k:
        return 0.0
    v = np.lib.stride_tricks.sliding_window_view(a, k)
    return float(np.unique(v, axis=0).shape[0] / v.shape[0])


def max_repeat_run(a: np.ndarray) -> int:
    n = len(a)
    best = 0
    for i in range(n):
        for j in range(i + 1, n):
            k = 0
            while j + k < n and a[i + k] == a[j + k]:
                k += 1
            if k > best:
                best = k
    return best


def has_8gram_span(a: np.ndarray, k=8, times=3) -> bool:
    """是否存在同一 k-gram 连续出现 ≥ times 次。"""
    if len(a) < k * times:
        return False
    for i in range(len(a) - k * times + 1):
        first = a[i:i + k]
        ok = True
        for t in range(1, times):
            if not np.array_equal(first, a[i + t * k:i + (t + 1) * k]):
                ok = False
                break
        if ok:
            return True
    return False


def grams8(a: np.ndarray) -> set:
    if len(a) < 8:
        return set()
    return {a[i:i + 8].tobytes() for i in range(len(a) - 7)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt_31b_v2/latest.pt")
    ap.add_argument("--n", type=int, default=len(PROMPTS), help="题量（冒烟时用小数）")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temp", default="0,0.7", help="逗号分隔的温度")
    ap.add_argument("--samples", type=int, default=5, help="temp>0 时每条采几个样本")
    ap.add_argument("--ban-ngram", type=int, default=0,
                    help=">1 时对贪心启用 no_repeat_ngram（第三种解码，用于定性贪心坍缩）")
    ap.add_argument("--top-p", type=float, default=1.0,
                    help="核采样阈值（2026-11-10 补：K2/MiniCPM5 的官方口径是 0.95）")
    ap.add_argument("--min-p", type=float, default=0.0,
                    help="min-p 截断（MiniCPM5 明确说 min_p>0 会加剧复读，官方建议 0）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cap-gb", type=float, default=10.0)
    ap.add_argument("--out", default="/root/monitor/rep")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    m, step, vocab, device = load_model(a.ckpt, a.device, a.cap_gb)
    temps = [float(x) for x in a.temp.split(",") if x.strip()]
    prompts = PROMPTS[: max(1, min(a.n, len(PROMPTS)))]
    outdir = pathlib.Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    samples, per_prompt_grams = [], {}
    for cat, prompt in prompts:
        ids = tk.encode(prompt).ids[-1024:]
        for temp in temps:
            n_rep = a.samples if temp > 0 else 1
            for s_i in range(n_rep):
                new = generate(m, ids, a.max_new, device, temp, seed=1000 + s_i,
                               ban_ngram=(a.ban_ngram if temp <= 1e-6 else 0),
                               top_p=a.top_p, min_p=a.min_p)
                txt = tk.decode(new) if new else ""
                arr = np.asarray(new, dtype=np.int64)
                b = txt.encode("utf-8") or b"\x00"
                rec = {
                    "cat": cat, "temp": temp, "sample": s_i,
                    "n_tokens": len(new),
                    #: ⭐ 2026-11-10：两个新字段。
                    #   `hit_limit` —— 撞到 max_new 上限（= 没自己停）。K2 的官方口径是
                    #   「被截断的推理算失败，不是算短一点」，我们的老指标把它当正常。
                    #   `blank` —— 只吐空白/换行（= 退化输出）。25% 那次 rep_span 被两条
                    #   纯空白样本显著抬高，单列出来才看得见。
                    "hit_limit": len(new) >= a.max_new,
                    "blank": not any(ch.isalnum() for ch in txt.replace("\n", "").replace("⏎", "")),
                    "text": txt[:400].replace("\n", " ⏎ "),
                    "distinct1": distinct_n(arr, 1), "distinct2": distinct_n(arr, 2),
                    "distinct3": distinct_n(arr, 3), "distinct4": distinct_n(arr, 4),
                    "rep_span": bool(has_8gram_span(arr)),
                    "max_repeat_run": max_repeat_run(arr),
                    "zlib_ratio": len(zlib.compress(b, 6)) / len(b),
                    "eos_early": len(new) < 8,
                }
                #: ⭐ 2026-11-11：表层合规（半角标点 / 千分位串 / OCR 残字）
                hw, dr, jk = punct_stats(txt)
                rec["half_width_pct"] = hw
                rec["digit_run"] = dr
                rec["junk_hits"] = jk
                samples.append(rec)
                if temp > 0:
                    per_prompt_grams.setdefault((cat, prompt), []).append(grams8(arr))

    #: 跨样本重叠：同一 prompt 的多次采样之间 8-gram 集合的平均 Jaccard
    jac = []
    for key, gs in per_prompt_grams.items():
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                u = len(gs[i] | gs[j])
                if u:
                    jac.append(len(gs[i] & gs[j]) / u)

    greedy = [s for s in samples if s["temp"] <= 1e-6]
    summary = {
        "n_samples": len(samples),
        "distinct3": float(np.mean([s["distinct3"] for s in greedy])) if greedy else None,
        "distinct3_all": float(np.mean([s["distinct3"] for s in samples])),
        "rep_span_pct": float(np.mean([1 if s["rep_span"] else 0 for s in samples])),
        "max_repeat_run_median": float(np.median([s["max_repeat_run"] for s in samples])),
        "max_repeat_run_p90": float(np.percentile([s["max_repeat_run"] for s in samples], 90)),
        "zlib_ratio": float(np.mean([s["zlib_ratio"] for s in samples])),
        "eos_early_pct": float(np.mean([1 if s["eos_early"] else 0 for s in samples])),
        "cross_sample_overlap": float(np.mean(jac)) if jac else None,
        "mean_tokens": float(np.mean([s["n_tokens"] for s in samples])),
        #: 2026-11-10 新增：撞上限比例 / 纯空白比例 / 解码口径。
        #: `hit_limit_pct` 与 rep_span 一起看：rep_span 高 + hit_limit 低 = 文本里绕圈；
        #: 两个都高 = 根本没学会停。
        "hit_limit_pct": float(np.mean([1 if s.get("hit_limit") else 0 for s in samples])),
        "blank_pct": float(np.mean([1 if s.get("blank") else 0 for s in samples])),
        #: 2026-11-11：表层合规三件套
        "half_width_pct": float(np.mean([s.get("half_width_pct", 0.0) for s in samples])),
        "digit_run_pct": float(np.mean([1 if s.get("digit_run") else 0 for s in samples])),
        "junk_pct": float(np.mean([1 if s.get("junk_hits") else 0 for s in samples])),
        "decode": {"temp": list(temps), "top_p": a.top_p, "min_p": a.min_p,
                   "ban_ngram": a.ban_ngram, "max_new": a.max_new, "samples": a.samples},
    }

    verdict = {}
    d3 = summary["distinct3"]
    if d3 is not None:
        verdict["distinct3"] = ("预警" if d3 < TH["distinct3_bad"]
                                else ("健康" if d3 > TH["distinct3_ok"] else "中间"))
    verdict["rep_span_pct"] = ("预警" if summary["rep_span_pct"] > TH["rep_span_bad"]
                               else ("健康" if summary["rep_span_pct"] < TH["rep_span_ok"]
                                     else "中间"))
    mr = summary["max_repeat_run_median"]
    verdict["max_repeat_run"] = ("预警" if mr > TH["max_repeat_bad"]
                                 else ("健康" if mr <= TH["max_repeat_ok"] else "中间"))
    zr = summary["zlib_ratio"]
    verdict["zlib_ratio"] = ("预警" if zr < TH["zlib_bad"]
                             else ("正常" if TH["zlib_ok"][0] <= zr <= TH["zlib_ok"][1]
                                   else "中间"))
    verdict["eos_early_pct"] = ("异常" if summary["eos_early_pct"] > TH["eos_early_bad"]
                                else ("健康" if summary["eos_early_pct"] < TH["eos_early_ok"]
                                      else "中间"))
    #: 「撞上限」按 K2-Horizon 的口径当失败看：被截断的输出不能算合格回答。
    hl = summary["hit_limit_pct"]
    verdict["hit_limit_pct"] = ("预警" if hl > 0.20
                                else ("健康" if hl < 0.05 else "中间"))
    #: 2026-11-11：表层合规。半角标点按「每百汉字个数」判：>2 个算被 OCR 语料带歪。
    hw = summary["half_width_pct"]
    verdict["half_width_pct"] = ("预警" if hw > 2.0 else ("健康" if hw < 0.5 else "中间"))
    verdict["digit_run_pct"] = "预警" if summary["digit_run_pct"] > 0.05 else "健康"
    verdict["junk_pct"] = "预警" if summary["junk_pct"] > 0.05 else "健康"

    tag = a.tag or ("step_%08d" % step)
    payload = {"step": step, "progress": step / TOTAL_STEPS, "arch": None,
               "max_new": a.max_new, "temps": temps, "thresholds": TH,
               "summary": summary, "verdict": verdict, "samples": samples}
    (outdir / (tag + ".json")).write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    csvp = outdir / "trend.csv"
    new_file = not csvp.is_file()
    with csvp.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new_file:
            #: distinct3_all（含 temp>0 采样）必须一起记：只看贪心会把「解码塌缩」
            #: 误读成「模型塌缩」—— 4% 那一点就是贪心 0.195 而采样 0.528。
            w.writerow(["step", "progress", "distinct3_greedy", "distinct3_all",
                        "rep_span_pct", "max_repeat_run_median", "max_repeat_run_p90",
                        "zlib_ratio", "eos_early_pct", "cross_sample_overlap",
                        "mean_tokens"])
        w.writerow(["%d" % step, "%.4f" % (step / TOTAL_STEPS),
                    "%.4f" % (summary["distinct3"] or 0),
                    "%.4f" % summary["distinct3_all"],
                    "%.4f" % summary["rep_span_pct"],
                    "%.1f" % summary["max_repeat_run_median"],
                    "%.1f" % summary["max_repeat_run_p90"],
                    "%.4f" % summary["zlib_ratio"],
                    "%.4f" % summary["eos_early_pct"],
                    "%.4f" % (summary["cross_sample_overlap"] or 0),
                    "%.1f" % summary["mean_tokens"]])

    print("\n=== step %d（%.2f%%）· %d 样本 · %.1fs ==="
          % (step, 100 * step / TOTAL_STEPS, len(samples), time.time() - t0))
    for k in ("distinct3", "distinct3_all", "rep_span_pct", "max_repeat_run_median",
              "max_repeat_run_p90", "zlib_ratio", "eos_early_pct",
              "hit_limit_pct", "blank_pct",
              "half_width_pct", "digit_run_pct", "junk_pct",
              "cross_sample_overlap", "mean_tokens"):
        v = summary[k]
        print("  %-22s %s   %s" % (k, ("%.4f" % v) if isinstance(v, float) else v,
                                   verdict.get(k, "")))
    print("\n  判定：%s" % json.dumps(verdict, ensure_ascii=False))
    print("  写出 %s 与 trend.csv" % (outdir / (tag + ".json")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
