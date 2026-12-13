# -*- coding: utf-8 -*-
"""导出 223k raw 答卷到 E 盘（含事实判定标记 + 可读预览）。"""
import json, pathlib, re, urllib.request
from concurrent.futures import ThreadPoolExecutor

KEY = pathlib.Path(".cache/_ds_key.txt").read_text(encoding="utf-8").strip()
URL = "https://api.deepseek.com/chat/completions"
SYS = ("你是严格事实审核员。逐条判断答案是否存在明显事实错误。只输出 JSON 数组，元素为 yes/no。")
BENCH = {"v3": pathlib.Path("docs/bench/bench300-v3.json"),
         "supp": pathlib.Path("docs/bench/supp_200.json"),
         "tool": pathlib.Path("docs/bench/tool_125.json")}
OUT = pathlib.Path(r"E:\checkpoint\oss-audit-20261213")


def items():
    out = {}
    for suite, p in BENCH.items():
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                out[(suite, int(it["id"]))] = it
    return out


def call(payload):
    body = {"model": "deepseek-chat", "temperature": 0,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": payload}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    return json.loads(urllib.request.urlopen(req, timeout=180).read().decode())["choices"][0]["message"]["content"]


def check(batch):
    payload = "\n\n".join(f"【题{i+1}】问题：{str(d['q'])[:400]}\n答案：{str(d['text'])[:900]}"
                          for i, d in enumerate(batch))
    try:
        txt = call(payload + "\n\n只输出 JSON 数组。")
        arr = json.loads(re.search(r"\[.*?\]", txt, re.S).group(0))
        if len(arr) == len(batch):
            return ["bad" if str(v).lower().startswith("y") else "ok" for v in arr]
    except Exception:
        pass
    return ["?"] * len(batch)


def main():
    imap = items()
    OUT.mkdir(parents=True, exist_ok=True)
    src = pathlib.Path(".cache/base223raw_610.jsonl")
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
    fact = [r for r in rows if (str(r.get("suite")), int(r.get("qid") or 0)) in imap
            and imap[(str(r["suite"]), int(r["qid"]))].get("dim") in ("knowledge", "domain")]
    batches = [fact[i:i + 10] for i in range(0, len(fact), 10)]
    verdicts = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for v in ex.map(check, batches):
            verdicts.extend(v)
    flag = {(str(r["suite"]), int(r["qid"])): v for r, v in zip(fact, verdicts)}

    out = []
    for r in rows:
        key = (str(r.get("suite")), int(r.get("qid") or 0))
        it = imap.get(key, {})
        out.append({"suite": key[0], "qid": key[1], "dim": it.get("dim"),
                    "q": it.get("q"), "answer": r.get("text"),
                    "len": len(str(r.get("text") or "")),
                    "fact_flag": flag.get(key, "")})
    with (OUT / "base223_raw_610_answers.jsonl").open("w", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")

    # CSV（Excel 可开）
    import csv
    with (OUT / "base223_raw_610_answers.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "qid", "dim", "question", "answer", "len", "fact_flag"])
        for o in out:
            w.writerow([o["suite"], o["qid"], o["dim"], o["q"], o["answer"], o["len"], o["fact_flag"]])

    # 可读预览：前 40 题
    with (OUT / "base223_raw_preview.txt").open("w", encoding="utf-8") as f:
        f.write("223k 基座 raw 610 答卷预览（前 40 题）\n" + "=" * 60 + "\n\n")
        for o in out[:40]:
            f.write(f"[{o['suite']}-{o['qid']} · {o['dim']} · {o['len']}字 · 事实:{o['fact_flag'] or '-'}]\n")
            f.write(f"问：{o['q']}\n答：{o['answer']}\n\n")

    n_bad = sum(1 for v in flag.values() if v == "bad")
    n_ok = sum(1 for v in flag.values() if v == "ok")
    print("exported", len(out), "rows; fact wrong", n_bad, "ok", n_ok, "->", OUT)


if __name__ == "__main__":
    main()
