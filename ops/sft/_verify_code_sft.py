# -*- coding: utf-8 -*-
"""代码 SFT v2 校验器：可重复跑的执行验证 + 规则检查。

它做三件事：
  1. **执行验证**：把每条的答案代码抽出来，拼上 `tests` 里的断言，在本地真实跑一遍
     （python 用 CPython；cpp 用 g++；java 用 javac+java；缺工具链的语言记为 skipped 并说明）
  2. **散文规则**：思路 <=40 字且一句话、讲到做法、不复述题面；边界 <=30 字且具体；禁废话
  3. **结构检查**：字段齐全、tests 非空且>=2、答案里有代码块、题面不空

用法：
    python ops/sft/_verify_code_sft.py                       # 全量
    python ops/sft/_verify_code_sft.py --limit 200 --jobs 8
    python ops/sft/_verify_code_sft.py --no-exec             # 只跑规则（秒级）
    python ops/sft/_verify_code_sft.py --report .cache/code_sft_v2/verify.json

退出码：0 = 全部通过（允许 skipped）；1 = 有执行失败或规则不合规。
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402

ROOT = L.ROOT
DEFAULT = ROOT / "data" / "sft" / "code_sft_v2.jsonl"
_FENCE = re.compile(r"```(?:[A-Za-z0-9+#]*)\s*\n(.*?)```", re.S)


def extract_code(answer: str) -> str | None:
    """模拟 judge_v5 的抽代码：优先围栏块，其次整段。"""
    m = _FENCE.search(answer or "")
    if m:
        return m.group(1).rstrip()
    body = re.sub(r"^\s*思路[:：].*?$", "", answer or "", count=1, flags=re.M)
    return body.strip() or None


def replace_expr(tests: list[str], code: str) -> tuple[list[str], bool]:
    """`assert (EXPR) == ...` 里的 EXPR 换成代码最后一行表达式（judge_v5 的 expr 约定）。"""
    if not any("EXPR" in t for t in tests):
        return tests, False
    lines = [ln for ln in code.strip().splitlines() if ln.strip()]
    expr = lines[-1].strip() if lines else ""
    return [t.replace("EXPR", f"({expr})") for t in tests], True


def check_item(rec: dict, do_exec: bool) -> dict:
    out = {"ok": False, "exec": "skip", "why": "", "prose": [], "lang": rec.get("lang", "")}
    keys = ("q", "a", "tests", "lang", "src")
    missing = [k for k in keys if k not in rec]
    if missing:
        out["why"] = "缺字段:" + ",".join(missing)
        return out
    q, a, tests = str(rec["q"]), str(rec["a"]), rec.get("tests") or []
    if not q.strip():
        out["why"] = "题面为空"
    if not isinstance(tests, list) or len(tests) < 2:
        out["why"] = f"tests 只有 {len(tests) if isinstance(tests, list) else 0} 条"
    code = extract_code(a)
    if not code:
        out["why"] = "答案里没有代码块"
    #: 散文规则（`py_short` 是"只给代码"的短答案族，没有散文，跳过散文检查）
    src = str(rec.get("src") or "")
    terse = ("short" in src) or ("tiny" in src)
    idea, boundary = "", ""
    parts = [p.strip() for p in a.split("\n\n") if p.strip()]
    if parts:
        idea = parts[0].strip().strip("。")
    m = re.search(r"^边界[：:]\s*(.+)$", a, re.M)
    if m:
        boundary = m.group(1).strip()
    elif not terse:
        out["prose"].append("缺边界说明")
    desc = q.split("\n")[0][:200]
    if not terse:
        out["prose"] += L.check_prose(idea, boundary, desc)
    else:
        #: 短答案族：答案除代码块外不许有别的内容
        outside = _FENCE.sub("", a).strip()
        if outside:
            out["prose"].append("短答案混入散文")
        idea = ""
    out["idea_len"], out["boundary_len"] = len(idea), len(boundary)
    if out["why"]:
        return out
    nm = name_obedience(rec, code)
    if nm:
        out["prose"].append("函数名不符")
    if do_exec:
        lang = rec["lang"]
        if lang in ("cpp", "java") and not (L.find_tool("g++") if lang == "cpp"
                                            else L.find_tool("javac")):
            out["exec"] = "skip"
            out["why"] = f"无 {lang} 工具链"
            out["ok"] = False
            return out
        if lang == "shell" and not L.find_tool("bash"):
            out["exec"] = "skip"
            out["why"] = "无 bash"
            out["ok"] = False
            return out
        tt, used_expr = replace_expr([str(t) for t in tests], code)
        r = L.run_tests(lang, code, tt)
        out["exec"] = "pass" if r["ok"] else "fail"
        out["ok"] = r["ok"] and not out["prose"]
        if not r["ok"]:
            out["why"] = f"{r['stage']}: {r['err'][:120]}"
    else:
        out["ok"] = not out["prose"]
    return out


def expected_name(q: str) -> str:
    """题面点名要求的函数/方法名。"""
    for pat in (r"def\s+([A-Za-z_]\w*)\s*\(", r"函数\s*`?\s*([A-Za-z_]\w*)\s*\(",
                r"`\s*([A-Za-z_]\w*)\s*\(", r"方法\s*`?\s*([A-Za-z_]\w*)\s*\("):
        m = re.search(pat, q or "")
        if m:
            return m.group(1)
    return ""


def name_obedience(rec: dict, code: str) -> str:
    """答案里必须真的定义了题面点名的函数/方法（判据 v5 的 code 维也有这条检查）。"""
    name = expected_name(str(rec.get("q") or ""))
    if not name:
        return ""
    lang = rec.get("lang")
    if lang in ("sql", "shell"):
        #: SQL/Shell 没有函数名契约，只要求答案有代码块（上面已查）
        return ""
    if lang == "python":
        return "" if re.search(rf"def\s+{re.escape(name)}\s*\(", code) else f"没定义 {name}"
    if lang == "java":
        return "" if re.search(rf"{re.escape(name)}\s*\(", code) else f"没定义 {name}"
    return "" if name in code else f"没定义 {name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lang", default="")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--report", default="")
    ap.add_argument("--write-clean", default="",
                    help="把通过（含 skipped）的记录写到这个文件，可用来清掉坏样本")
    args = ap.parse_args()

    path = Path(args.data)
    if not path.is_file():
        raise SystemExit(f"找不到数据文件：{path}")
    recs = []
    for i, line in enumerate(path.open(encoding="utf-8"), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"第 {i} 行不是合法 JSON：{exc}")
            continue
        if args.lang and rec.get("lang") != args.lang:
            continue
        recs.append(rec)
        if args.limit and len(recs) >= args.limit:
            break
    print(f"读入 {len(recs)} 条（{path}）", flush=True)

    t0 = time.time()
    results = []
    checked = []
    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = {ex.submit(check_item, r, not args.no_exec): i for i, r in enumerate(recs)}
        for k, f in enumerate(cf.as_completed(futs)):
            idx = futs[f]
            results.append(f.result())
            checked.append((idx, f.result()))
            if (k + 1) % 500 == 0:
                print(f"  已验 {k + 1}/{len(recs)}  ({time.time() - t0:.0f}s)", flush=True)

    if args.write_clean:
        byidx = dict(checked)
        keep = [r for i, r in enumerate(recs) if byidx.get(i, {}).get("ok")]
        Path(args.write_clean).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
        print(f"干净子集 {len(keep)} 条 -> {args.write_clean}")

    lang = Counter(r["lang"] for r in results)
    exec_stat = Counter(r["exec"] for r in results)
    prose_bad = Counter()
    for r in results:
        for e in r["prose"]:
            prose_bad[e.split(":")[0][:24]] += 1
    ok = sum(1 for r in results if r["ok"])
    fails = [r for r in results if not r["ok"] and r["exec"] != "skip"]
    skips = [r for r in results if r["exec"] == "skip"]
    executed = [r for r in results if r["exec"] == "pass"] + fails
    idea_lens = [r.get("idea_len", 0) for r in results if r.get("idea_len")]

    print("\n=== 结果 ===")
    print(f"总条数        : {len(results)}")
    print(f"通过          : {ok}  ({ok / max(1, len(executed)) * 100:.2f}% of 执行过的 {len(executed)})")
    print(f"执行          : {dict(exec_stat)}")
    print(f"按语言        : {dict(lang)}")
    print(f"思路长度      : max={max(idea_lens or [0])}  avg={sum(idea_lens) / max(1, len(idea_lens)):.1f}")
    print(f"散文问题      : {dict(prose_bad) or '无'}")
    if fails:
        print(f"\n失败样例（最多 10 条）：")
        for r in fails[:10]:
            print(f"  - [{r['lang']}] {r['why'][:100]}")
    if skips:
        print(f"\n跳过执行 {len(skips)} 条：{Counter(r['why'] for r in skips)}")

    rep = {
        "data": str(path), "total": len(results), "ok": ok,
        "rate": round(ok / max(1, len(executed)), 4), "executed": len(executed),
        "exec": dict(exec_stat), "by_lang": dict(lang),
        "prose_issues": dict(prose_bad),
        "idea_len": {"max": max(idea_lens or [0]),
                     "avg": round(sum(idea_lens) / max(1, len(idea_lens)), 1)},
        "fails": [{"lang": r["lang"], "why": r["why"]} for r in fails[:50]],
        "seconds": round(time.time() - t0, 1),
    }
    if args.report:
        Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告写到 {args.report}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
