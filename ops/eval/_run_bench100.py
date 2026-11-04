"""bench_100_v1 统一评测器：四类题、四种判分。

为什么不能沿用 bench_logic 的评测器
----------------------------------
`bench_100_v1.json` 的四类题**结构完全不同**：

  logic      {id,type,q,a,rubric}                    文字答案 → rubric 判
  regs       {id,type,topic,q,expected,rubric}       要求引 citation+pasal
  contract   {id,type,q,gold[],rubric}               输出 JSON → 与 gold 算 F1
  calc       {id,type,q,answer,tolerance,formula}    数值 → |Δ|≤tol

而且**prompt 模板也不同**：计算题要「只输出数值」，合同题要「只输出 JSON 数组」。

判分规则（照 _meta.scoring）
---------------------------
· logic     0 / 0.5 / 1，按 rubric 关键词
· regs      citation 命中 + 0.5，pasal 命中 + 0.5
· contract  (culprit, risk) 配对的 F1；level/依据 各 +0.1，上限 0.2
· calc      |作答 − answer| ≤ tolerance 记 1

用法
----
    python _run_bench100.py --ckpt <path.pt> --out answers.jsonl
    python _run_bench100.py --answers answers.jsonl --model name   # 只判分
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

BENCH = pathlib.Path("/root/repo/docs/bench/bench_100_v1.json")
if not BENCH.is_file():
    BENCH = pathlib.Path(__file__).resolve().parents[2] / "docs" / "bench" / "bench_100_v1.json"

#: 各类题的 prompt 包装
PROMPT = {
    "logic": "问：{q}\n答：",
    "regs": "问：{q}\n答：",
    "contract": "问：{q}\n答：",
    "calc": "问：{q}\n答：",
}


def load_bench() -> dict:
    return json.loads(BENCH.read_text(encoding="utf-8"))


#: ── 判分 ────────────────────────────────────────────────
def is_degenerate(ans: str) -> tuple[bool, str]:
    """检测退化输出（乱码/复读/中英乱串）。

    ⚠️ 2026-11-04 必须加这个：第一版判分器从参考答案抽「数字+大写字母」做子串匹配，
    结果模型输出的乱文里碰巧有「5」「2」就得分，logic 类虚报到 38.8%。
    先识别退化，直接判 0，才是诚实的。
    """
    a = (ans or "").strip()
    if len(a) < 8:
        return True, "过短"
    #: 复读：任一 6-gram 出现 ≥4 次
    import collections as _c
    cnt = _c.Counter(a[i:i + 6] for i in range(len(a) - 5))
    if cnt and cnt.most_common(1)[0][1] >= 4:
        return True, f"复读（{cnt.most_common(1)[0][0]!r}×{cnt.most_common(1)[0][1]}）"
    #: 字符多样性过低
    if len(set(a)) / len(a) < 0.18:
        return True, "字符多样性过低"
    #: 中英乱串比例：连续 3 个以上纯拉丁/纯数字片段夹杂过多
    latin_runs = re.findall(r"[A-Za-z]{3,}", a)
    if len(latin_runs) >= 8 and len(re.findall(r"[\u4e00-\u9fff]", a)) < len(a) * 0.3:
        return True, "中英乱串"
    return False, ""


def grade_logic(ans: str, ref: str, rubric: str) -> tuple[float, str]:
    """logic：先排除退化输出，再按 rubric 关键词。

    收紧点：
      · 退化输出直接 0（不再靠碰巧命中数字得分）
      · 满分要求命中 ≥2 个**不同**关键点（单个数字巧合不算）
    """
    a = ans or ""
    bad, why_bad = is_degenerate(a)
    if bad:
        return (0.0, f"退化输出：{why_bad}")

    #: ⚠️ 单字母（A/B/C）**不能当关键词**——任何乱文提到 B 就命中。
    #: 只认中文多字关键词 + 数字（数字要够长，个位数太容易巧合）。
    words = {w for w in ("悖论", "自相矛盾", "无法", "不一定", "不能", "两种", "堆",
                         "第二名", "热水", "元笑话", "反笑话", "单独同意", "不一致",
                         "矛盾", "无解", "真话", "说谎", "带上", "带回", "自洽") if w in ref}
    nums = {n for n in re.findall(r"\d+(?:\.\d+)?", ref) if len(n) >= 2}   #: 个位数不算
    keys = words | nums

    #: 推理标记：有这些词说明在讲道理而不是复述
    reason_mark = any(k in a for k in ("因为", "所以", "设", "则", "若", "验证",
                                       "推出", "矛盾", "因此", "由于"))

    if not keys:
        #: 抽不出可靠关键词 → 只按"是否像在推理"给半分，并标注需人工复核
        if reason_mark and len(a) >= 40:
            return (0.5, "无可抽关键词，仅按推理标记给 0.5（需人工复核）")
        return (0.0, "无可抽关键词且无推理标记")

    hits = [k for k in keys if k in a]
    n = len(hits)
    #: ⚠️ 满分**必须 ≥2 个不同关键词**。单个关键词哪怕配了"因为"也最多 0.5——
    #: 因为乱文经常命中一个词并带因果连词（"是谎，因为…构成犯罪"），
    #: 给它满分就是把噪声当能力。0.5 档会转到人工复核，不会丢。
    if n >= 2:
        return (1.0, f"命中 {n}/{len(keys)}：{','.join(hits[:4])}"
                     + ("（含推理）" if reason_mark else ""))
    if n >= 1:
        return (0.5, f"仅命中 {n}/{len(keys)}：{','.join(hits[:3])}（需人工复核）")
    return (0.0, f"未命中（0/{len(keys)}）")


def grade_regs(ans: str, expected) -> tuple[float, str]:
    """regs：citation 精确命中 +0.5，pasal 精确命中 +0.5。

    `expected` 是**字典** `{"citation": "PMK No. 136/2024", "pasal": "5"}`，
    不是字符串——这里两种形态都兼容。
    """
    a = (ans or "").lower().replace(" ", "")
    sc, why = 0.0, []

    if isinstance(expected, dict):
        cite = str(expected.get("citation") or "")
        pasal = str(expected.get("pasal") or "")
        if pasal and re.search(rf"(pasal|第)\s*{re.escape(pasal.lower())}\b", a) or \
           (pasal and f"pasal{pasal}" in a):
            sc += 0.5
            why.append("pasal✓")
        else:
            why.append("pasal✗")
        #: citation 允许归一化：去掉空格/点号后做子串匹配
        c_norm = cite.lower().replace(" ", "").replace(".", "")
        if c_norm and c_norm[:24] in a.replace(".", ""):
            sc += 0.5
            why.append("citation✓")
        else:
            why.append("citation✗")
        return (sc, " ".join(why))

    #: 兜底：字符串形态
    e = str(expected or "")
    pasals = set(re.findall(r"pasal\s+(\d+[a-z]?)", e.lower())) | \
             set(re.findall(r"第\s*(\d+)\s*条", e))
    cites = set(re.findall(r"(undang-undang[^,.;\n]{0,60}|peraturan[^,.;\n]{0,60})", e.lower()))
    if pasals and any(p in a for p in pasals):
        sc += 0.5
        why.append("pasal✓")
    else:
        why.append("pasal✗")
    if cites and any(c[:20] in a for c in cites):
        sc += 0.5
        why.append("citation✓")
    else:
        why.append("citation✗")
    return (sc, " ".join(why))


def grade_contract(ans: str, gold: list) -> tuple[float, str]:
    """contract：(culprit, risk) 配对的 F1 + level/依据 附加分（≤0.2）。"""
    txt = (ans or "").strip()
    #: 抽 JSON 数组（容忍前后有解释文字）
    m = re.search(r"\[.*\]", txt, re.S)
    pred = []
    if m:
        try:
            pred = json.loads(m.group(0))
        except Exception:
            pred = []
    if not isinstance(pred, list):
        pred = []

    def pairs(items):
        out = set()
        for it in items:
            if not isinstance(it, dict):
                continue
            c = str(it.get("culprit") or it.get("条款") or "")[:12]
            r = str(it.get("risk") or it.get("风险") or "")[:12]
            if c or r:
                out.add((c, r))
        return out

    P, G = pairs(pred), pairs(gold if isinstance(gold, list) else [])
    if not P or not G:
        return (0.0, f"解析失败 pred={len(P)} gold={len(G)}")
    tp = len(P & G)
    prec = tp / len(P)
    rec = tp / len(G)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    #: 附加分：level / 依据 出现
    bonus = 0.0
    if any(isinstance(it, dict) and it.get("level") for it in pred):
        bonus += 0.1
    if any(isinstance(it, dict) and (it.get("依据") or it.get("basis")) for it in pred):
        bonus += 0.1
    return (min(1.0, f1 + bonus), f"P={prec:.2f} R={rec:.2f} F1={f1:.2f} +{bonus:.1f}")


def grade_calc(ans: str, answer: float, tol: float) -> tuple[float, str]:
    """calc：抽第一个数字，|Δ| ≤ tolerance 记 1。"""
    a = (ans or "").replace(",", "").replace("，", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", a)
    if not nums:
        return (0.0, "未抽出数字")
    try:
        v = float(nums[0])
    except Exception:
        return (0.0, "数字解析失败")
    d = abs(v - float(answer))
    if d <= tol:
        return (1.0, f"{v} vs {answer} Δ={d:.2f}≤{tol}")
    return (0.0, f"{v} vs {answer} Δ={d:.2f}>{tol}")


GRADERS = {"logic": None, "regs": None, "contract": None, "calc": None}


def grade_one(cat: str, item: dict, ans: str) -> tuple[float, str]:
    if cat == "logic":
        return grade_logic(ans, item.get("a") or item.get("reference") or "",
                           item.get("rubric") or "")
    if cat == "regs":
        return grade_regs(ans, item.get("expected") or item.get("a") or "")
    if cat == "contract":
        return grade_contract(ans, item.get("gold") or [])
    if cat == "calc":
        return grade_calc(ans, float(item.get("answer") or 0),
                          float(item.get("tolerance") or 0))
    return (0.0, "未知类别")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="ckpt 路径（跑推理）")
    ap.add_argument("--answers", default="", help="已有答案 jsonl（只判分）")
    ap.add_argument("--out", default="/root/autodl-tmp/bench100_answers.jsonl")
    ap.add_argument("--model", default="")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--no-repeat", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="每类最多跑多少题（调试用）")
    a = ap.parse_args()

    bench = load_bench()
    cats = ["logic", "regs", "contract", "calc"]

    answers: dict[str, str] = {}
    if a.answers:
        for line in open(a.answers, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                answers[r["id"]] = r.get("answer") or ""
        model = a.model or "from-file"
    elif a.ckpt:
        return run_inference(a, bench, cats, answers)
    else:
        print("要么 --ckpt，要么 --answers")
        return 2

    #: 判分
    tot, rows = 0.0, []
    per = {}
    for cat in cats:
        arr = bench.get(cat) or []
        s = 0.0
        for it in arr:
            ans = answers.get(it["id"], "")
            sc, why = grade_one(cat, it, ans)
            s += sc
            rows.append({"id": it["id"], "cat": cat, "score": sc, "reason": why,
                         "answer": ans[:300]})
        per[cat] = (s, len(arr))
        tot += s

    n_all = sum(len(bench.get(c) or []) for c in cats)
    print(f"\n===== {model} =====")
    for cat in cats:
        s, n = per[cat]
        print(f"  {cat:9s} {s:5.1f} / {n:3d}  ({s/max(n,1)*100:5.1f}%)")
    print(f"  {'合计':9s} {tot:5.1f} / {n_all:3d}  ({tot/max(n_all,1)*100:5.1f}%)")

    out = pathlib.Path(a.out).with_suffix(".scored.json")
    out.write_text(json.dumps({"model": model, "total": tot, "max": n_all,
                               "per_category": {k: {"score": v[0], "n": v[1]}
                                                for k, v in per.items()},
                               "items": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n→ {out}")
    return 0


def run_inference(a, bench: dict, cats: list[str], answers: dict) -> int:
    """跑模型生成答案。按 meta.arch 选 modern/legacy。"""
    import torch
    from tokenizers import Tokenizer
    sys.path.insert(0, "/root/repo")
    from research.pretrain500 import GPT500

    torch.manual_seed(1)
    tk = Tokenizer.from_file("/root/autodl-tmp/tokenizer65k/tokenizer.json")
    ck = torch.load(a.ckpt, map_location="cuda", weights_only=False)
    cfg = (ck.get("meta") or {}).get("arch_cfg") or {}
    if not cfg:
        raise SystemExit("ckpt 无 meta.arch_cfg")
    arch = (cfg.get("arch") or "legacy").lower()
    modern = arch == "modern"
    print(f"架构 {arch} → modern={modern} · tie={cfg.get('tie', False)}")
    model = GPT500(vocab=cfg.get("vocab", 65536), d=cfg["d"], n_layer=cfg["layers"],
                   n_head=cfg["heads"], n_kv=cfg["kv_heads"], hidden=cfg["hidden"],
                   max_seq=cfg.get("max_seq", 4096), modern=modern,
                   tie=bool(cfg.get("tie", False))).cuda().eval()
    sd = ck.get("model") or ck
    own = model.state_dict()
    miss = [k for k in own if k not in sd]
    print(f"  缺键 {len(miss)} · 参数 {sum(p.numel() for p in model.parameters()):,}")
    model.load_state_dict(sd, strict=False)
    if ck.get("head") is not None and hasattr(model, "head"):
        model.head.load_state_dict(ck["head"], strict=False)

    out_path = pathlib.Path(a.out)
    with out_path.open("w", encoding="utf-8") as fh:
        for cat in cats:
            arr = bench.get(cat) or []
            if a.limit:
                arr = arr[:a.limit]
            for it in arr:
                prompt = PROMPT[cat].format(q=it["q"])
                ids = tk.encode(prompt).ids
                cur = torch.tensor([ids], dtype=torch.long, device="cuda")
                gen: list[int] = []
                with torch.no_grad():
                    for _ in range(a.n):
                        o = model(cur[:, -min(cur.shape[1], 1024):])
                        lg = (o[0] if isinstance(o, tuple) else o)[:, -1, :].float()
                        if gen:
                            uniq = torch.tensor(sorted(set(gen)), device=lg.device)
                            vals = lg[0, uniq]
                            lg[0, uniq] = torch.where(vals > 0, vals / a.rep_penalty,
                                                      vals * a.rep_penalty)
                        if a.temp > 0:
                            nxt = torch.multinomial(torch.softmax(lg / a.temp, -1), 1)
                        else:
                            nxt = lg.argmax(-1, keepdim=True)
                        t = int(nxt)
                        gen.append(t)
                        cur = torch.cat([cur, nxt], dim=1)
                        if t == 1:
                            break
                text = tk.decode(gen, skip_special_tokens=True)
                fh.write(json.dumps({"id": it["id"], "cat": cat, "q": it["q"][:80],
                                     "answer": text}, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"  {it['id']} {len(text):4d} 字", flush=True)
    print(f"\n答案 → {out_path}（重新运行时用 --answers 判分）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
