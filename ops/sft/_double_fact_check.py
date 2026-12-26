# -*- coding: utf-8 -*-
"""两遍独立事实检查（批量版，2026-12-13）：两个不同提示词各查一遍，任一遍判错即剔除。

用法：python ops/sft/_double_fact_check.py --sft mix_v6.jsonl --out mix_v6.factdouble.jsonl --workers 8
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

P1 = ("你是严格事实审核员。下列每条给出问题与答案。逐条判断答案是否存在明显事实错误"
      "（数字错、概念错、与专业/常识冲突）。只输出 JSON 数组，元素为 yes（有错）或 no（无误）。")
P2 = ("你是事实校对员。逐条阅读问题与答案：若答案中的关键事实断言（数字、定义、因果、法规条款）"
      "全部正确输出 pass，存在至少一处明显错误输出 fail。只输出 JSON 数组，元素为 pass 或 fail。")

FACT_TAGS = {"knowledge", "know", "wikidata", "k12", "domain_oss", "domain_policy", "short_know"}
BATCH = 10


def call(sys_prompt: str, payload: str) -> str:
    body = {"model": "deepseek-chat", "temperature": 0,
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"].strip()


def parse_arr(text: str, n: int, kind: str):
    m = re.search(r"\[.*?\]", text, re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(arr, list) or len(arr) != n:
        return None
    out = []
    for v in arr:
        s = str(v).strip().lower()
        if kind == "p1":
            out.append("bad" if s.startswith("y") else ("ok" if s.startswith("n") else "unknown"))
        else:
            out.append("bad" if s.startswith("f") else ("ok" if s.startswith("p") else "unknown"))
    return out


def check_batch(batch, kind):
    prompt = "；".join(f"格式：数组元素 {kind}" for _ in [0])
    payload = "\n\n".join(f"【题{i+1}】问题：{str(d.get('prompt'))[:400]}\n答案：{str(d.get('answer'))[:800]}"
                          for i, d in enumerate(batch))
    try:
        txt = call(P1 if kind == "p1" else P2, payload)
        v = parse_arr(txt, len(batch), kind)
        if v:
            return v
    except Exception:
        pass
    return ["unknown"] * len(batch)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="<HOME>/_double_report.json")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    rows = [json.loads(l) for l in pathlib.Path(a.sft).read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    fact = [d for d in rows if d.get("tag") in FACT_TAGS]
    print(f"总行 {len(rows)}，事实型 {len(fact)}；两遍检查开始", flush=True)

    bad = set()
    unknown = 0
    batches = [fact[i:i + BATCH] for i in range(0, len(fact), BATCH)]
    print(f"批次 {len(batches)} × 2 遍", flush=True)

    def run(job):
        batch, kind = job
        return kind, batch, check_batch(batch, kind)

    jobs = [(b, "p1") for b in batches] + [(b, "p2") for b in batches]
    done = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for kind, batch, verdicts in ex.map(run, jobs):
            for d, v in zip(batch, verdicts):
                if v == "bad":
                    bad.add(id(d))
                elif v == "unknown":
                    unknown += 1
            done += 1
            if done % 200 == 0:
                print(f"  batches {done}/{len(jobs)} bad={len(bad)} unknown={unknown}", flush=True)

    kept = 0
    with pathlib.Path(a.out).open("w", encoding="utf-8") as f:
        for d in rows:
            if d.get("tag") in FACT_TAGS and id(d) in bad:
                continue
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            kept += 1
    rep = {"total": len(rows), "fact": len(fact), "bad": len(bad), "unknown": unknown, "kept": kept}
    pathlib.Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("完成:", rep, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
