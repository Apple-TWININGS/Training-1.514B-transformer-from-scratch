# -*- coding: utf-8 -*-
"""把 50 条抽检 / 610 分析 / 统计数字填进 `docs/sft/code-sft-v2-20261211.md`。

跑完 `_merge_code_sft_v2.py`、`_verify_code_sft.py`、`_spotcheck50.py`、`_sim_610_code.py`
之后执行本脚本，报告里的 {{占位符}} 会被真实数字替换（可重复跑，幂等）。
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402

ROOT = L.ROOT
CACHE = ROOT / ".cache" / "code_sft_v2"
MD = ROOT / "docs" / "sft" / "code-sft-v2-20261211.md"
DATA = ROOT / "data" / "sft" / "code_sft_v2.jsonl"
SOURCE_KINDS = {"py_func", "py_algo", "py_data", "py_bugfix", "py_expr", "py_short", "py_tiny",
                "cpp", "java"}

JUDGE = {
    181: ("可赢", "一行切片表达式 `t[::-1]`"),
    182: ("可赢", "一行取模表达式 `n % 2 == 0`"),
    183: ("可赢", "极简 rev ≈ 30 token"),
    184: ("可赢", "循环计数（不用 .count）"),
    185: ("可赢", "`sum(x for x in v if x%2==0)`"),
    186: ("可赢", "`d.get(name)`"),
    187: ("可赢", "取模+整除回文（题面禁转字符串）"),
    194: ("可赢", "切片表达式"),
    195: ("可赢", "`a.count(x)` 表达式"),
    196: ("可赢", "取模表达式"),
    197: ("可赢", "列表推导式"),
    198: ("赢不了", "判据把 for 头拼到整段脚本后面 → NameError（题面只让写循环头）"),
    199: ("可赢", "切片反转，不碰 reversed"),
    200: ("可赢", "列表推导式筛偶数"),
    201: ("可赢", "`s.count(c)`"),
    259: ("可赢", "`max(a,b,c)`"),
    260: ("赢不了", "题面没给函数名，判据却要求 `count_a`"),
    261: ("赢不了", "同上，判据要求 `total`/`sum_list`"),
    262: ("可赢", "元音集合计数"),
    263: ("可赢", "循环 + 条件判断"),
    264: ("可赢", "split + Counter"),
    265: ("可赢", "嵌套推导式"),
    266: ("赢不了", "题面要求 print，判据比 stdout；数据集没有 print 族"),
    267: ("赢不了", "同上"),
    284: ("可赢", "回文字符串判断（输入是整数列表）"),
}


def pct(vs: list[int], p: float) -> int:
    vs = sorted(vs)
    return vs[int(len(vs) * p)] if vs else 0


def token_table(rows: list[dict]) -> tuple[str, int, float]:
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(ROOT / "tokenizer65k" / "tokenizer.json"))
        n = lambda s: len(tk.encode(s, add_special_tokens=False).ids)  # noqa: E731
        note = "用仓库自带 65k tokenizer 实测"
    except Exception:  # noqa: BLE001
        n = lambda s: int(len(s) / 1.6)  # noqa: E731
        note = "tokenizer 不可用，按 1.6 字符/token 估算"
    lens = [n(r["a"]) for r in rows]
    by = Counter()
    for r in rows:
        key = re.sub(r"gen_v2_", "", r["src"])
        by[key] += 1
    lines = [f"| 族 | 条数 | 答案 token 中位数 | ≤64 tok 占比 |", "|---|---|---|---|"]
    for key, cnt in by.most_common():
        sub = [n(r["a"]) for r in rows if re.sub(r"gen_v2_", "", r["src"]) == key]
        lines.append(f"| {key} | {cnt} | {pct(sub, 0.5)} | "
                     f"{100 * sum(1 for x in sub if x <= 64) / len(sub):.0f}% |")
    lines.append(f"| **全部** | **{len(rows)}** | **{pct(lens, 0.5)}** | "
                 f"**{100 * sum(1 for x in lens if x <= 64) / len(lens):.0f}%** |")
    lines.append("")
    lines.append(f"（{note}；p90 = {pct(lens, 0.9)} token，max = {max(lens)} token）")
    return "\n".join(lines), pct(lens, 0.5), 100 * sum(1 for x in lens if x <= 64) / len(lens)


def item_table() -> str:
    p = CACHE / "sim610.json"
    sim = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"rows": []}
    lines = ["| id | max_tok | 判据类型 | 判定 | 理由 |", "|---|---|---|---|---|"]
    for r in sim.get("rows", []):
        qid = r["id"]
        verdict, why = JUDGE.get(qid, ("?", ""))
        lines.append(f"| {qid} | {r['max_tok']} | {r.get('kind', '?')} | {verdict} | {why} |")
    return "\n".join(lines)


def main():
    rows = [json.loads(ln) for ln in DATA.open(encoding="utf-8") if ln.strip()]
    ver = json.loads((CACHE / "verify.json").read_text(encoding="utf-8")) \
        if (CACHE / "verify.json").exists() else {}
    leg = json.loads((CACHE / "legacy_stats.json").read_text(encoding="utf-8"))
    spot = json.loads((CACHE / "spotcheck.json").read_text(encoding="utf-8")) \
        if (CACHE / "spotcheck.json").exists() else {}
    sim = json.loads((CACHE / "sim610.json").read_text(encoding="utf-8")) \
        if (CACHE / "sim610.json").exists() else {"ok": 0}

    by_lang = Counter(r["lang"] for r in rows)
    by_src = Counter(r["src"] for r in rows)
    tests = [len(r["tests"]) for r in rows]
    total = len(rows)
    py, cpp, java = by_lang.get("python", 0), by_lang.get("cpp", 0), by_lang.get("java", 0)
    new_n = sum(n for s, n in by_src.items() if s.startswith("gen_v2_") or
                s in ("fix_v8_code_func", "fix_v8_code_func_mix"))
    legacy_kept = by_src.get("fix_v8_code_func", 0) + by_src.get("fix_v8_code_func_mix", 0)
    legacy_prompt = by_src.get("fix_v8_code_func", 0)
    legacy_mix = by_src.get("fix_v8_code_func_mix", 0)
    short_n = sum(n for s, n in by_src.items() if "short" in s or "tiny" in s)

    src_lines = ["| src | 条数 | 含义 |", "|---|---|---|"]
    meaning = {
        "fix_v8_code_func": "旧数据：题面示例重建测试",
        "fix_v8_code_func_mix": "旧数据：题面示例 + 答案自测混合",
        "gen_v2_py_func": "新生成 Python 函数题", "gen_v2_py_algo": "新生成 Python 算法题",
        "gen_v2_py_data": "新生成 Python 数据处理题", "gen_v2_py_bugfix": "新生成 Python bug 修复题",
        "gen_v2_py_expr": "新生成 Python 一行表达式题", "gen_v2_py_short": "新生成 只给代码 题",
        "gen_v2_py_tiny": "新生成 极简函数题（≤5 行）",
        "gen_v2_cpp_func": "新生成 C++17 函数题", "gen_v2_java_func": "新生成 Java 17 方法题",
    }
    for s, n in by_src.most_common():
        src_lines.append(f"| `{s}` | {n} | {meaning.get(s, '')} |")

    vblock = []
    if ver:
        vblock.append("| 项 | 值 |")
        vblock.append("|---|---|")
        vblock.append(f"| 通过 | {ver['ok']}/{ver['total']}（{ver['rate'] * 100:.2f}%） |")
        vblock.append(f"| 执行结果 | {ver['exec']} |")
        vblock.append(f"| 按语言 | {ver['by_lang']} |")
        vblock.append(f"| 思路长度 | max={ver['idea_len']['max']}，avg={ver['idea_len']['avg']} |")
        vblock.append(f"| 散文问题 | {ver['prose_issues'] or '无'} |")
        vblock.append(f"| 耗时 | {ver['seconds']}s |")
        vblock.append("")
        vblock.append("跑法：`python ops/sft/_verify_code_sft.py --jobs 12 --report "
                      ".cache/code_sft_v2/verify.json`（python 用 CPython 子进程、cpp 用 g++、java 用 javac+java）")
    else:
        vblock.append("（未找到 verify.json）")

    tbl, median, p64 = token_table(rows)

    vals = {
        "TOTAL": f"{total}",
        "NEW_N": f"{new_n - legacy_kept}",
        "PY_N": f"{py}", "PY_PCT": f"{py / total * 100:.1f}",
        "CPP_N": f"{cpp}", "CPP_PCT": f"{cpp / total * 100:.1f}",
        "JAVA_N": f"{java}", "JAVA_PCT": f"{java / total * 100:.1f}",
        "SRC_TABLE": "\n".join(src_lines),
        "TESTS_MIN": f"{min(tests)}", "TESTS_AVG": f"{sum(tests) / len(tests):.1f}",
        "TESTS_MAX": f"{max(tests)}",
        "VERIFY_PASS": f"{ver.get('rate', 0) * 100:.2f}%" if ver else "TBD",
        "VERIFY_TOTAL": f"{ver.get('total', 'TBD')}", "VERIFY_FAIL": f"{ver.get('total', 0) - ver.get('ok', 0)}",
        "VERIFY_BLOCK": "\n".join(vblock),
        "LEGACY_IN": f"{leg['in']}", "LEGACY_KEPT": f"{legacy_kept}",
        "LEGACY_KEEP_PCT": f"{legacy_kept / leg['in'] * 100:.1f}",
        "LEGACY_DROP": f"{leg['in'] - legacy_kept}",
        "LEGACY_PARSED": f"{leg['parsed']}", "LEGACY_EXEC_FAIL": f"{leg['exec_fail']}",
        "LEGACY_NOTEST": f"{leg['no_tests']}", "LEGACY_PROSE_FAIL": f"{leg['prose_fail']}",
        "LEGACY_PROMPT_TESTS": f"{legacy_prompt}", "LEGACY_SELFASSERT": f"{legacy_mix}",
        "LEGACY_TESTS_AVG": f"{sum(len(r['tests']) for r in rows if r['src'].startswith('fix_')) / max(1, legacy_kept):.1f}",
        "SPOT_OK": f"{spot.get('ok_prose', 'TBD')}", "SPOT_BAD": f"{spot.get('bad_prose', 'TBD')}",
        "SPOT_EXEC": f"{spot.get('exec_ok', 'TBD')}/{spot.get('n', 50)}",
        "SPOT_COVER": f"{spot.get('cover_ok', 'TBD')}",
        "SPOT_BLOCK": spot.get("block", "（未找到 spotcheck.json）"),
        "BENCH_ANALYSIS": "",  # 手写在报告中，不覆盖
        "TOKEN_TABLE": tbl, "MEDIAN_TOK": f"{median}", "PCT64": f"{p64:.1f}",
        "ITEM_TABLE": item_table(),
        "SIM_OK": f"{sim.get('ok', 'TBD')}",
        "SHORT_N": f"{short_n}", "SHORT_PCT": f"{short_n / total * 100:.1f}",
    }
    text = MD.read_text(encoding="utf-8")
    for k, v in vals.items():
        if v == "":
            continue
        text = text.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[A-Z0-9_]+\}\}", text)
    MD.write_text(text, encoding="utf-8")
    print(f"填充完成：{total} 条；剩余占位符 {left}")


if __name__ == "__main__":
    main()
