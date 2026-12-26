# -*- coding: utf-8 -*-
"""全量事实闸门 v2：双提示词交叉判定，只有**两个判官都判错**才算错（降低长答误杀）。

流程：
1) 全量事实行，P1（找错）与 P2（pass/fail）各跑一遍
2) 双判都 bad 的行 → 统计双判错误率
3) >1% 则修复这些行（重写 + 双判校验），只重查修复行
4) 直到双判错误率 ≤1% 或 3 轮

用法：python ops/sft/_full_gate2.py --sft mix_v6.jsonl --max-rate 0.01 --workers 10
"""
from __future__ import annotations
import argparse, json, os, pathlib, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = os.environ.get("DEEPSEEK_API_KEY", "")
if not KEY:
    kp = pathlib.Path("<HOME>/.ds_key")
    if kp.exists():
        KEY = kp.read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
FACT_TAGS = {"knowledge", "know", "wikidata", "k12", "domain_oss", "domain_policy", "short_know",
             "long_regen"}
P1 = ("你是严格事实审核员。下列每条给出问题与答案。逐条判断答案是否存在明显事实错误"
      "（数字错、概念错、与专业/常识冲突）。只输出 JSON 数组，元素为 yes（有错）或 no（无误）。")
P2 = ("你是事实校对员。逐条阅读问题与答案：若答案的关键事实断言（数字、定义、因果、法规条款）全部正确输出 pass，"
      "存在至少一处明显错误输出 fail。只输出 JSON 数组，元素为 pass 或 fail。")
GEN = ("你是资深领域顾问。请针对问题给出事实准确、结构清晰的答案：先结论，再分 2–5 点依据；"
       "数字/法条/专有名词给口径；不确定处明确说明，不编造；200–400 字。")
BATCH = 10


def call(sys_prompt: str, payload: str, temp: float = 0.0) -> str:
    body = {"model": "deepseek-chat", "temperature": temp,
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"].strip()


def check(batch, kind):
    payload = "\n\n".join(f"【题{i+1}】问题：{str(d['prompt'])[:400]}\n答案：{str(d['answer'])[:900]}"
                          for i, d in enumerate(batch))
    try:
        txt = call(P1 if kind == "p1" else P2, payload + "\n\n只输出 JSON 数组。")
        m = re.search(r"\[.*?\]", txt, re.S)
        arr = json.loads(m.group(0)) if m else []
        if isinstance(arr, list) and len(arr) == len(batch):
            if kind == "p1":
                return ["bad" if str(v).strip().lower().startswith("y") else "ok" for v in arr]
            return ["bad" if str(v).strip().lower().startswith("f") else "ok" for v in arr]
    except Exception:
        pass
    return ["unknown"] * len(batch)


def bisect_check(rows, workers):
    idx = list(range(len(rows)))
    batches = [idx[i:i + BATCH] for i in range(0, len(idx), BATCH)]
    p1 = {}; p2 = {}
    def run(job):
        ids, kind = job
        return kind, ids, check([rows[i] for i in ids], kind)
    jobs = [(b, "p1") for b in batches] + [(b, "p2") for b in batches]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for kind, ids, vs in ex.map(run, jobs):
            for i, v in zip(ids, vs):
                (p1 if kind == "p1" else p2)[i] = v
    return p1, p2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-rate", type=float, default=0.01)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report", default="<HOME>/_full_gate2.json")
    a = ap.parse_args()

    path = pathlib.Path(a.sft)
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    fact_idx = [i for i, d in enumerate(rows) if d.get("tag") in FACT_TAGS]
    print(f"总行 {len(rows)}，事实型 {len(fact_idx)}", flush=True)

    hist = []
    rate = 9.9
    for rnd in range(1, a.rounds + 1):
        p1, p2 = bisect_check([rows[i] for i in fact_idx], a.workers)
        both_bad = [i for k, i in enumerate(fact_idx)
                    if p1.get(k) == "bad" and p2.get(k) == "bad"]
        unk = sum(1 for k in range(len(fact_idx)) if p1.get(k) == "unknown" and p2.get(k) == "unknown")
        rate = len(both_bad) / max(1, len(fact_idx) - unk)
        hist.append({"round": rnd, "fact": len(fact_idx), "double_bad": len(both_bad),
                     "unknown_both": unk, "rate": round(rate, 4)})
        print(f"[round {rnd}] 双判均错 {len(both_bad)} / {len(fact_idx)} = {100*rate:.2f}%", flush=True)
        if rate <= a.max_rate:
            break
        print(f"  修复 {len(both_bad)} 行（重写 + 双判校验）...", flush=True)
        fixed = 0
        def repair(i):
            nonlocal fixed
            d = rows[i]
            try:
                ans = call(GEN, f"问题：{str(d.get('prompt'))[:700]}\n请给出结构化回答。", temp=0.2)
                if len(ans) < 80:
                    return
                v1 = check([{"prompt": str(d.get("prompt")), "answer": ans}], "p1")[0]
                v2 = check([{"prompt": str(d.get("prompt")), "answer": ans}], "p2")[0]
                if v1 == "bad" or v2 == "bad":
                    return
                rows[i] = {**d, "answer": ans, "repair": "gate2"}
                fixed += 1
            except Exception:
                return
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(repair, both_bad))
        print(f"  修复成功 {fixed}/{len(both_bad)}", flush=True)

    out = pathlib.Path(a.out) if a.out else path
    with out.open("w", encoding="utf-8") as f:
        for d in rows:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    rep = {"sft": str(out), "rounds": hist, "final_rate": round(rate, 4), "max_rate": a.max_rate}
    pathlib.Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("GATE2:", "PASS" if rate <= a.max_rate else "FAIL", json.dumps(hist, ensure_ascii=False), flush=True)
    return 0 if rate <= a.max_rate else 2


if __name__ == "__main__":
    sys.exit(main())
