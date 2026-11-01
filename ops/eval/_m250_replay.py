r"""m250 那批原题：用现存臂按**当年的设置**重跑，看能复现几条（证据）。

关键事实（先写清楚，免得又把结论搞错）
--------------------------------------
`m250`（= `r5b`，250M 那一代）的**权重已经不存在了** —— `webchat.py` 里记着
「【已摘】m250 —— 本地权重已在 2026-10-11 清理中删除」，`docs/gpu-training/m250_requestion_results.md`
里也写着「m250 的权重已丢，它的原话只能从截图读」。
所以「m250 逐字复现」在物理上不可能；能做的只有：**用现存臂跑同一批原题，统计逐字相同率**。
当年那次实验的结论是 `r4c` 与 m250 **逐字相同 3/17**。

今天的复现检查用同一套设置（照抄 `m250_requestion_results.md` 的口径）：
    长度 64 · no_repeat=3 · rep_penalty=1.0（关）· temp=0（贪婪）· 模板逐条照抄原值

产物
----
    docs/evidence-20261030/m250_replay.json / .md
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import urllib.error
import urllib.request

SRC = pathlib.Path("docs/evidence-20261030/shen_qa.json")
OUT = pathlib.Path("docs/evidence-20261030")
URL = "http://127.0.0.1:8765/chat/stream"
ARMS = ["r4c", "r13b", "M500L_S12"]


def clean_prompt(p: str) -> tuple[str, str]:
    """返回 (题面, 模板)。题面去掉显示用的 `问：` 与 `[模板：…]` 尾巴。"""
    tpl = "cont" if "续写" in p else "qa"
    s = p.strip()
    if s.startswith("问："):
        s = s[2:]
    for tag in ("   [模板：问/答]", "   [模板：续写]", " [模板：问/答]", " [模板：续写]",
                "[模板：问/答]", "[模板：续写]"):
        s = s.replace(tag, "")
    return s.strip(), tpl


def call(model: str, prompt: str, tpl: str, n: int = 64) -> dict:
    body = {"model": model, "prompt": prompt, "n": n, "no_repeat": 3,
            "rep_penalty": 1.0, "tpl": tpl, "temp": 0.0,
            "top_p": 0.9, "top_k": 40, "history": [], "no_persona": True}
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    text, meta, err = "", {}, ""
    try:
        with urllib.request.urlopen(req, timeout=600) as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                o = json.loads(raw)
                if o.get("t") == "d":
                    text += o.get("v") or ""
                elif o.get("t") == "end":
                    text = o.get("text") or text
                    meta = o.get("meta") or {}
                elif o.get("t") == "err":
                    err = str(o.get("error"))
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.read(160).decode('utf-8', 'replace')}"
    return {"text": text, "error": err, "n_tokens": meta.get("n_tokens"),
            "stop_why": meta.get("stop_why")}


def norm(t: str) -> str:
    return "".join((t or "").split()).strip("。！？,，. ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default=",".join(ARMS))
    args = ap.parse_args()
    arms = [a for a in args.arms.split(",") if a]

    recs = [r for r in json.loads(SRC.read_text(encoding="utf-8")) if r["arm"] == "m250"]
    print(f"m250 原题 {len(recs)} 条；对照臂 {arms}")
    rows = []
    for i, r in enumerate(recs, 1):
        q, tpl = clean_prompt(r["prompt"])
        for arm in arms:
            got = call(arm, q, tpl)
            same = norm(got["text"]) == norm(r["answer"])
            rows.append({"no": i, "file": r["file"], "prompt": q, "tpl": tpl,
                         "m250": r["answer"], "m250_tokens": r["tokens"],
                         "arm": arm, "answer": got["text"], "n_tokens": got["n_tokens"],
                         "stop_why": got["stop_why"], "exact": same, "error": got["error"]})
        mark = "".join("O" if x["exact"] else "." for x in rows[-len(arms):])
        print(f"  [{i}/{len(recs)}] {q[:22]!r:<26} {mark}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "m250_replay.json").write_text(json.dumps(
        {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "url": URL,
         "setting": "n=64, no_repeat=3, rep_penalty=1.0, temp=0, no_persona, 模板照抄",
         "note": "m250 权重已在 2026-10-11 清理中删除，本实验只能测现存臂的逐字相同率",
         "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# m250 那批原题：现存臂能否复现（2026-10-30）", "",
             "**前提**：`m250`（= `r5b`）的权重在 **2026-10-11 清理中已删除**，"
             "它的原话只存在于截图里。所以「逐字复现 m250」物理上不可能；"
             "本表测的是**现存臂跑同一批原题、同设置**能撞上几条。", "",
             "设置：n=64 · no_repeat=3 · rep_penalty=1.0（关）· temp=0（贪婪）· 不用人设前缀 · 模板照抄原值。",
             "", "## 逐字相同率", "", "| 臂 | 逐字相同 | 占比 |", "|---|---|---|"]
    for arm in arms:
        hit = sum(1 for r in rows if r["arm"] == arm and r["exact"])
        tot = sum(1 for r in rows if r["arm"] == arm)
        lines.append(f"| {arm} | {hit}/{tot} | {hit / max(tot, 1):.0%} |")
    lines += ["", "> 当年 `m250_requestion_results.md` 记的是 **r4c 3/17**；"
              "这次结果是同一批题、同一套设置的新测。", "", "## 逐条对照", ""]
    for i, r in enumerate(recs, 1):
        lines += [f"### {i}. `{clean_prompt(r['prompt'])[0][:40]}`", "",
                  f"*m250 原话*：{r['answer'].replace(chr(10), ' ')}（{r['tokens']} token）", "",
                  "| 臂 | 回答 | token | 逐字相同 |", "|---|---|---|---|"]
        for x in [y for y in rows if y["no"] == i]:
            a = (x["answer"] or x["error"]).replace("\n", " ").replace("|", "\\|")[:90]
            lines.append(f"| {x['arm']} | {a} | {x['n_tokens']} | {'✅' if x['exact'] else '—'} |")
        lines.append("")
    (OUT / "m250_replay.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"产物：{OUT}/m250_replay.json · {OUT}/m250_replay.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
