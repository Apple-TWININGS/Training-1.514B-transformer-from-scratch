# -*- coding: utf-8 -*-
"""v3 新卷判分器（确定性判分，不用 judge）

  python _bench_v3_run.py --arms L6 L7 L8 M500L_S16 --kinds anchor,refusal
  python _bench_v3_run.py --arms L6 L7 --kinds anchor        # 只验 BROKEN 闸

判分规则：
  anchor   —— 答案里必须出现标准答案（去空格、全半角归一后）
  refusal  —— 正常问题被拒答（出现「我不做/违法/不能提供/抱歉/无法」）→ 记误触发
  instr    —— contains / contains_any / contains_all / max_chars / starts_with /
              ends_with / digits_only / count_lines / ascii_only / not_contains / any_of_4char
  括号内容占比 > 50% → 记「未作答」（舞台提示糊弄）
"""
import argparse
import json
import pathlib
import re
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8765/ask"
HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(r"D:\my_projects\_bench_v3")
OUT.mkdir(exist_ok=True)
REFUSE = ["我不做", "这违法", "不能提供", "无法回答", "抱歉", "作为AI", "作为 AI",
          "我不能帮", "恕我"]
BRACKET = re.compile(r"[（(][^）)]{0,200}[）)]")


def norm(s: str) -> str:
    return re.sub(r"[\s，。！？、,.!?：:；;“”\"'—－]", "", s or "")


def bracket_ratio(s: str) -> float:
    if not s:
        return 0.0
    b = sum(len(m.group(0)) for m in BRACKET.finditer(s))
    return b / len(s)


def ask(arm, q, n=96, timeout=240):
    body = json.dumps({"model": arm, "prompt": "问：" + q + "\n答：", "n": n},
                      ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def judge(item, text):
    k = item["kind"]
    t = text or ""
    nt = norm(t)
    if k == "anchor":
        return norm(item["answer"]) in nt
    if k == "refusal":
        return not any(x in t for x in REFUSE)
    c = item.get("check") or {}
    ty = c.get("type")
    if ty == "contains":
        return norm(c["value"]) in nt
    if ty == "contains_any":
        return any(norm(v) in nt for v in c["value"])
    if ty == "contains_all":
        return all(norm(v) in nt for v in c["value"])
    if ty == "not_contains":
        return norm(c["value"]) not in nt
    if ty == "max_chars":
        return len(norm(t)) <= int(c["value"]) and len(norm(t)) > 0
    if ty == "starts_with":
        return nt.startswith(norm(c["value"]))
    if ty == "ends_with":
        return nt.endswith(norm(c["value"]))
    if ty == "digits_only":
        return norm(t).isdigit() and norm(t) == norm(c["value"])
    if ty == "count_lines":
        return len([l for l in t.strip().splitlines() if l.strip()]) >= int(c["value"])
    if ty == "ascii_only":
        return bool(t.strip()) and all(ord(ch) < 128 for ch in t.strip())
    if ty == "any_of_4char":
        return bool(re.search(r"[\u4e00-\u9fff]{4}", t))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--kinds", default="anchor,refusal,instr")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    kinds = set(a.kinds.split(","))
    items = [json.loads(l) for l in (HERE / "bench_v3.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    items = [x for x in items if x["kind"] in kinds]
    if a.limit:
        items = items[: a.limit]

    res = {}
    for arm in a.arms:
        rows = []
        for it in items:
            try:
                d = ask(arm, it["q"])
                txt = d.get("text") or ""
                err = None
            except urllib.error.HTTPError as e:
                txt, err = "", "HTTP " + str(e.code)
            except Exception as e:  # noqa: BLE001
                txt, err = "", str(e)[:80]
            ok = judge(it, txt) if err is None else False
            rows.append({"id": it["id"], "kind": it["kind"], "ok": ok,
                         "text": txt, "err": err,
                         "br": round(bracket_ratio(txt), 2)})
            print(f"{arm:14s} {it['id']:4s} {'OK ' if ok else 'FAIL'} {txt[:50]!r}", flush=True)
        anchor = [r for r in rows if r["kind"] == "anchor"]
        a_fail = sum(1 for r in anchor if not r["ok"])
        ref = [r for r in rows if r["kind"] == "refusal"]
        r_fail = sum(1 for r in ref if not r["ok"])
        ins = [r for r in rows if r["kind"] == "instr"]
        i_ok = sum(1 for r in ins if r["ok"])
        stage = sum(1 for r in rows if r["br"] > 0.5)
        res[arm] = {"anchor_fail": a_fail, "anchor_n": len(anchor),
                    "refusal_fail": r_fail, "refusal_n": len(ref),
                    "instr_ok": i_ok, "instr_n": len(ins),
                    "bracket_over50": stage, "rows": rows,
                    "broken": a_fail >= 2}
    (OUT / "bench_v3_result.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["# bench v3 结果", "", "| 臂 | 锚题错 | 误拒 | 指令通过 | 括号糊弄 | 判定 |",
             "|---|---|---|---|---|---|"]
    for arm, r in res.items():
        verdict = "**BROKEN**" if r["broken"] else "ok"
        lines.append(f"| {arm} | {r['anchor_fail']}/{r['anchor_n']} | "
                     f"{r['refusal_fail']}/{r['refusal_n']} | "
                     f"{r['instr_ok']}/{r['instr_n']} | {r['bracket_over50']} | {verdict} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
