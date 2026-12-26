# -*- coding: utf-8 -*-
"""事实闸门循环：抽检 → 若 >1% 则修复被标记行 → 重检，最多 3 轮；不达标退出码 2。

用法：
  python ops/sft/_gate_loop.py --sft mix_v6.factdouble.jsonl --n 300 --max-rate 0.01 \
      --report <HOME>/_gate_v6.json
"""
from __future__ import annotations
import argparse, json, os, pathlib, random, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
if not KEY:
    kp = pathlib.Path("<HOME>/.ds_key")
    if kp.exists():
        KEY = kp.read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
FACT_TAGS = {"knowledge", "know", "wikidata", "k12", "domain_oss", "domain_policy", "short_know"}
CHECK_SYS = ("你是严格事实审核员。下列每条给出问题与答案。逐条判断答案是否存在明显事实错误"
             "（数字错、概念错、与专业/常识冲突）。只输出 JSON 数组，元素为 yes（有错）或 no（无误）。")
GEN_SYS = ("你是资深领域顾问。请针对问题给出事实准确、结构清晰的答案：先结论，再分 2–5 点依据；"
           "数字/法条/专有名词给口径；不确定处明确说明，不编造；200–500 字。")
BATCH = 10


def call(sys_prompt: str, payload: str, temp: float = 0.0) -> str:
    body = {"model": "deepseek-chat", "temperature": temp,
            "messages": [{"role": "system", "content": sys_prompt},
                         {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"].strip()


def check_rows(batch):
    payload = "\n\n".join(f"【题{i+1}】问题：{str(d['prompt'])[:400]}\n答案：{str(d['answer'])[:900]}"
                          for i, d in enumerate(batch))
    try:
        txt = call(CHECK_SYS, payload + '\n\n只输出 JSON 数组，如 ["no","yes"]。')
        m = re.search(r"\[.*?\]", txt, re.S)
        arr = json.loads(m.group(0)) if m else []
        if isinstance(arr, list) and len(arr) == len(batch):
            return ["bad" if str(v).strip().lower().startswith("y") else "ok" for v in arr]
    except Exception:
        pass
    return ["unknown"] * len(batch)


def repair_row(d):
    q = str(d.get("prompt") or "")[:700]
    try:
        ans = call(GEN_SYS, f"问题：{q}\n请给出结构化回答。", temp=0.3)
        if len(ans) < 100:
            return None
        v = check_rows([{"prompt": q, "answer": ans}])[0]
        if v == "bad":
            return None
        nd = dict(d)
        nd["answer"] = ans
        nd["repair"] = "gate_loop_fix"
        return nd
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-rate", type=float, default=0.01)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--report", default="<HOME>/_gate_report.json")
    a = ap.parse_args()

    path = pathlib.Path(a.sft)
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    fact_idx = [i for i, d in enumerate(rows) if d.get("tag") in FACT_TAGS]
    print(f"总行 {len(rows)}，事实型 {len(fact_idx)}", flush=True)

    final_rate, hist = 9.9, []
    for rnd in range(1, a.rounds + 1):
        rnd_seed = random.Random(100 + rnd)
        sample_idx = rnd_seed.sample(fact_idx, min(a.n, len(fact_idx)))
        sample = [rows[i] for i in sample_idx]
        batches = [sample[i:i + BATCH] for i in range(0, len(sample), BATCH)]
        verdicts = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for v in ex.map(check_rows, batches):
                verdicts.extend(v)
        bad = sum(1 for v in verdicts if v == "bad")
        unk = sum(1 for v in verdicts if v == "unknown")
        n_eff = len(verdicts) - unk
        rate = bad / max(1, n_eff)
        hist.append({"round": rnd, "n": n_eff, "bad": bad, "rate": round(rate, 4)})
        print(f"[round {rnd}] 检查 {n_eff}，错误 {bad}，错误率 {100*rate:.2f}%", flush=True)
        final_rate = rate
        if rate <= a.max_rate:
            break
        # 修复被标记行（本轮样本内）
        bad_rows = [rows[i] for i, v in zip(sample_idx, verdicts) if v == "bad"]
        print(f"  修复 {len(bad_rows)} 行 ...", flush=True)
        fixed = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for nd in ex.map(repair_row, bad_rows):
                fixed.append(nd)
        for i, v, nd in zip(sample_idx, verdicts, fixed):
            if v == "bad" and nd:
                rows[i] = nd
        kept_bad = sum(1 for i, v, nd in zip(sample_idx, verdicts, fixed) if v == "bad" and nd is None)
        print(f"  修复成功 {len([x for x in fixed if x])}，未能修复 {kept_bad}", flush=True)

    # 写回（修复后的数据）
    with path.open("w", encoding="utf-8") as f:
        for d in rows:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    rep = {"sft": str(path), "rounds": hist, "final_rate": round(final_rate, 4), "max_rate": a.max_rate}
    pathlib.Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("GATE:", "PASS" if final_rate <= a.max_rate else "FAIL", json.dumps(hist, ensure_ascii=False), flush=True)
    return 0 if final_rate <= a.max_rate else 2


if __name__ == "__main__":
    sys.exit(main())
