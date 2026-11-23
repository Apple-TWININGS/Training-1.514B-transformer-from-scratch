# -*- coding: utf-8 -*-
"""抽检用：对指定 API 答卷重判一遍，**存逐题裁决**，并抽样导出 regex 与严判打架的题。

用法：python -u ops/eval/_judge_ds_audit.py kimi-k3 gpt-6-astra
产出：/root/autodl-tmp/eval/audit_<name>.jsonl（qid, suite, q, ref, a, ok, v）
      /root/autodl-tmp/eval/audit_sample_<name>.json（20 条抽样，打给人在本地看）
"""
import json, os, pathlib, sys, urllib.request

KEY = os.environ["DEEPSEEK_API_KEY"]
BASE = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"
BATCH = 10
E = pathlib.Path("/root/autodl-tmp/eval")
A = pathlib.Path("/root/autodl-tmp/api_runs")
SUITES = {"v3": "/root/repo/docs/bench/bench300-v3-1123.json",
          "tool": "/root/autodl-tmp/bench/tool_125.json",
          "supp": "/root/autodl-tmp/bench/supp_200.json"}
bench = {}
for s, p in SUITES.items():
    if pathlib.Path(p).is_file():
        for it in json.loads(pathlib.Path(p).read_text(encoding="utf-8")):
            bench[(s, int(it["id"]))] = it
#: 2026-11-23 试验记录：曾试过在 SYS 里加「格式合规」（题面要求只输出 JSON 却附了理由 → 0.5），
#: 结果判卷退化成“几乎全 0.5”（GPT-6 610 题里 425 题 0.5、总分 375.5，荒谬），已回退。
#: 结论：**内容由 LLM 判，格式约束交给 regex 的 check（len/contains/order）**，不要混在一个 prompt 里。
SYS = ("你是严格的阅卷老师。给每题：问题、参考要点、考生答案。只判事实与要求是否满足，不看长短文采。"
       "v=1 完全正确；v=0.5 部分正确；v=0 错、答非所问、或含编造事实。"
       "只输出 JSON：{\"results\":[{\"id\":1,\"v\":1},...]}")


def judge(batch):
    items = []
    for i, r in enumerate(batch, 1):
        items.append({"id": i, "q": str(r.get("q"))[:120],
                      "ref": str(r.get("_ref") or "")[:160],
                      "a": str(r.get("text") or "")[:320]})
    body = json.dumps({"model": MODEL, "temperature": 0,
                       "messages": [{"role": "system", "content": SYS},
                                    {"role": "user", "content": json.dumps(items, ensure_ascii=False)}],
                       "max_tokens": 500}).encode()
    req = urllib.request.Request(BASE, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode())
    t = d["choices"][0]["message"]["content"]
    return {int(x["id"]): float(x["v"]) for x in json.loads(t[t.find("{"): t.rfind("}") + 1])["results"]}


for name in sys.argv[1:]:
    f = A / ("%s_610_raw.jsonl" % name)
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    for r in rows:
        it = bench.get((str(r.get("suite") or "v3"), int(r.get("qid") or 0))) or {}
        r["_ref"] = str(it.get("want") or "") or str((it.get("check") or {}).get("all"))[:160]
    out = []
    for k in range(0, len(rows), BATCH):
        b = rows[k:k + BATCH]
        try:
            v = judge(b)
        except Exception as e:
            print("  批失败", k, str(e)[:50], flush=True)
            v = {}
        for i, r in enumerate(b, 1):
            out.append({"qid": r.get("qid"), "suite": r.get("suite") or "v3",
                        "dim": r.get("dim"), "q": str(r.get("q"))[:120],
                        "ref": str(r.get("_ref") or "")[:160],
                        "a": str(r.get("text") or "")[:320],
                        "ok": 1 if r.get("ok") in (True, "True", 1, "true") else 0,
                        "v": v.get(i, -1.0)})
    ds = sum(x["v"] for x in out if x["v"] >= 0)
    rg = sum(x["ok"] for x in out)
    (E / ("audit_%s.jsonl" % name)).write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out), encoding="utf-8")
    # 抽样：regex 判错但严判给 1 的（最容易放水的地方）+ regex 判对但严判给 0 的
    up = [x for x in out if x["ok"] == 0 and x["v"] == 1.0][:12]
    dn = [x for x in out if x["ok"] == 1 and x["v"] == 0.0][:8]
    (E / ("audit_sample_%s.json" % name)).write_text(
        json.dumps({"name": name, "n": len(out), "regex": rg, "ds": ds,
                    "up": up, "dn": dn}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{name}: n={len(out)} regex={rg} ds={ds:.1f} ({ds/len(out):.1%}) "
          f"打架 up={len(up)} dn={len(dn)}", flush=True)
print("DONE")
