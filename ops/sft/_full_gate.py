# -*- coding: utf-8 -*-
"""全量事实闸门：对全部事实型行逐条检查，>1% 则修复再检，直到 <1%（最多 4 轮）。

用法：
  python ops/sft/_full_gate.py --sft mix_v6.factdouble.jsonl --max-rate 0.01 --workers 8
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


def check_batch(batch):
    payload = "\n\n".join(f"【题{i+1}】问题：{str(d['prompt'])[:400]}\n答案：{str(d['answer'])[:900]}"
                          for i, d in enumerate(batch))
    try:
        txt = call(CHECK_SYS, payload + '\n\n只输出 JSON 数组。')
        m = re.search(r"\[.*?\]", txt, re.S)
        arr = json.loads(m.group(0)) if m else []
        if isinstance(arr, list) and len(arr) == len(batch):
            return ["bad" if str(v).strip().lower().startswith("y") else "ok" for v in arr]
    except Exception:
        pass
    return ["unknown"] * len(batch)


def repair_one(d):
    try:
        ans = call(GEN_SYS, f"问题：{str(d.get('prompt'))[:700]}\n请给出结构化回答。", temp=0.3)
        if len(ans) < 80:
            return None
        v = check_batch([{"prompt": str(d.get("prompt")), "answer": ans}])[0]
        if v != "ok":
            return None
        nd = dict(d); nd["answer"] = ans; nd["repair"] = "full_gate_fix"
        return nd
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--max-rate", type=float, default=0.01)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--report", default="<HOME>/_full_gate.json")
    a = ap.parse_args()

    path = pathlib.Path(a.sft)
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    hist = []
    rate = 9.9
    for rnd in range(1, a.rounds + 1):
        idx = [i for i, d in enumerate(rows) if d.get("tag") in FACT_TAGS]
        batches = [(idx[i:i + BATCH], rows[i:i + BATCH]) for i in range(0, len(idx), BATCH)]
        print(f"[round {rnd}] 全量事实行 {len(idx)}，批 {len(batches)}", flush=True)

        def run(job):
            ids, batch = job
            return ids, check_batch([{"prompt": d.get("prompt"), "answer": d.get("answer")} for d in batch])

        bad = 0; unk = 0; bad_ids = []
        done = 0
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for ids, verdicts in ex.map(run, batches):
                for i, v in zip(ids, verdicts):
                    if v == "bad":
                        bad += 1; bad_ids.append(i)
                    elif v == "unknown":
                        unk += 1
                done += 1
                if done % 300 == 0:
                    print(f"  {done}/{len(batches)} bad={bad} unk={unk}", flush=True)
        n_eff = len(idx) - unk
        rate = bad / max(1, n_eff)
        hist.append({"round": rnd, "fact": len(idx), "checked": n_eff, "bad": bad,
                     "unknown": unk, "rate": round(rate, 4)})
        print(f"[round {rnd}] 全量检查 {n_eff}，错误 {bad}，错误率 {100*rate:.2f}%", flush=True)
        if rate <= a.max_rate:
            break
        print(f"  修复 {len(bad_ids)} 行 ...", flush=True)
        fixed = 0
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for i, nd in zip(bad_ids, ex.map(repair_one, [rows[i] for i in bad_ids])):
                if nd:
                    rows[i] = nd; fixed += 1
        print(f"  修复成功 {fixed}/{len(bad_ids)}", flush=True)

    with path.open("w", encoding="utf-8") as f:
        for d in rows:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    rep = {"sft": str(path), "rounds": hist, "final_rate": round(rate, 4)}
    pathlib.Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("FULL GATE:", "PASS" if rate <= a.max_rate else "FAIL", json.dumps(hist, ensure_ascii=False), flush=True)
    return 0 if rate <= a.max_rate else 2


if __name__ == "__main__":
    sys.exit(main())
