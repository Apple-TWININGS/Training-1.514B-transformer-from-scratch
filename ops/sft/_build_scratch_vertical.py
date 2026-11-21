# -*- coding: utf-8 -*-
"""v8.4 数据①：竖式草稿（scratch_*.txt）→ SFT 问答对（2026-11-22）

输入（本机已有，2026-10-10/11 生成）：
    E:\\corpus_local\\小模型语料\\gen\\scratch_{add,add4,sub,mul1,mul2,mul3,div,paren}_*.txt
    每行：`3393+87=?｜个位 3+7+0=10，写0进1；…。所以是3480。`

输出：`docs/sft/scratch_vertical.jsonl`，字段 {prompt, answer, tag:"arith_vertical", op}

关键点：**答案全部重算校验**，不信任草稿里的数
  ① 表达式用受限 AST 求值（只允许整数 + - × ÷ 括号），得到 computed
  ② 草稿自带的 `所以是N` 必须等于 computed，否则丢弃并记账
  ③ 单列式（加/减/一位乘）再做一次结构校验：把每一步的「写d」按个位→高位拼起来，
     倒序后必须等于答案 —— 能抓住「步骤对、结论错」的草稿

用法：
    python ops/sft/_build_scratch_vertical.py            # 全量
    python ops/sft/_build_scratch_vertical.py --limit 20 # 冒烟
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import re
from collections import Counter

SRC_DIR = pathlib.Path(r"E:\corpus_local\小模型语料\gen")
OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "sft" / "scratch_vertical.jsonl"

LINE_RE = re.compile(r"^(?P<expr>.+?)=\?｜(?P<reason>.+)$")
ANS_RE = re.compile(r"所以是(-?\d+)\s*。?\s*$")
WRITE_RE = re.compile(r"写(\d)")
#: 一次运算就有完整「写d进c」链的草稿；乘两位数是两段再相加，另作别论
SINGLE_PASS_OPS = {"add", "add4", "sub", "mul1"}

#: 问法按算子分开：除法说「试商/余数」，两位乘法说「拆开再错位加」，
#: 括号题说「先算括号里」—— 问句与答案里的步骤必须对得上。
PROMPT_TPL: dict[str, list[str]] = {
    "add": [
        "问：用竖式算一下 {expr}，按个位、十位一位一位写清楚，注意进位。\n答：",
        "问：{expr} 等于多少？请写出竖式过程，说明每一位写几、进几。\n答：",
        "问：帮我用竖式计算 {expr}，不要直接给答案，先把每一位的加法列出来。\n答：",
        "问：计算 {expr}，要求竖式：从个位起逐位相加，最后再给出结果。\n答：",
    ],
    "sub": [
        "问：用竖式算一下 {expr}，按个位、十位一位一位写清楚，注意退位。\n答：",
        "问：{expr} 等于多少？请写出竖式过程，说明每一位写几、借几。\n答：",
        "问：帮我用竖式计算 {expr}，不要直接给答案，先把每一位的减法列出来。\n答：",
        "问：计算 {expr}，要求竖式：从个位起逐位相减，最后再给出结果。\n答：",
    ],
    "mul1": [
        "问：用竖式算一下 {expr}，按个位、十位一位一位写清楚，注意进位。\n答：",
        "问：{expr} 等于多少？请写出竖式过程，说明每一位写几、进几。\n答：",
        "问：帮我用竖式计算 {expr}，先把每一位的乘积和进位列出来。\n答：",
        "问：计算 {expr}，要求竖式：从个位起逐位相乘，最后再给出结果。\n答：",
    ],
    "mul2": [
        "问：用竖式算一下 {expr}，先分别乘、再错位相加，每一步都写出来。\n答：",
        "问：{expr} 等于多少？请按竖式拆成两次乘法，最后把两个部分积加起来。\n答：",
        "问：帮我用竖式计算 {expr}，不要直接给答案，先写每一段乘法，再写相加。\n答：",
        "问：计算 {expr}，要求竖式：个位乘一遍、十位乘一遍，错位后相加。\n答：",
    ],
    "div": [
        "问：用竖式算一下 {expr}，每一步写出试商和余数。\n答：",
        "问：{expr} 等于多少？请用竖式除法，一位一位地试商。\n答：",
        "问：帮我算 {expr}，要竖式：每一步说明乘了几、减去后余多少。\n答：",
        "问：计算 {expr}，要求竖式除法，最后再给出结果。\n答：",
    ],
    "paren": [
        "问：用竖式算一下 {expr}，先算括号里的，再算括号外的。\n答：",
        "问：{expr} 等于多少？请分两步：先算括号里，再算外面的运算。\n答：",
        "问：帮我用竖式计算 {expr}，括号内和括号外都要写出过程。\n答：",
        "问：计算 {expr}，要求写清顺序：括号里先算，再算括号外的部分。\n答：",
    ],
}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


def safe_eval(expr: str) -> int | None:
    """只允许整数四则运算的求值；除不尽返回 None。"""
    src = expr.replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")")
    src = src.replace(" ", "")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load, ast.Constant)):
            continue
        if isinstance(node, _ALLOWED_BINOPS):
            continue
        if isinstance(node, ast.USub):
            continue
        return None
    try:
        val = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, {})  # noqa: S307
    except ZeroDivisionError:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if abs(val - round(val)) > 1e-9:
        return None
    return int(round(val))


def op_of(name: str) -> str:
    return name.split("_")[1]


def format_answer(reason: str) -> str:
    """把一行草稿拆成竖式步骤（每步一行），保留「所以是N。」收尾。"""
    reason = reason.strip()
    lines: list[str] = []
    for part in reason.split("；"):
        part = part.strip().rstrip("。")
        if not part:
            continue
        for sent in part.split("。"):
            sent = sent.strip()
            if sent:
                lines.append(sent + "。")
    return "\n".join(lines)


def prompt_of(expr: str, op: str, idx: int) -> str:
    tpls = PROMPT_TPL.get(op) or PROMPT_TPL.get({"mul3": "mul2", "add4": "add"}.get(op, "")) \
        or PROMPT_TPL["add"]
    return tpls[idx % len(tpls)].format(expr=expr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=pathlib.Path, default=SRC_DIR)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 行（冒烟用）")
    ap.add_argument("--bad-report", type=pathlib.Path,
                    default=pathlib.Path(".cache/scratch_vertical_bad.txt"))
    args = ap.parse_args()

    files = sorted(args.src_dir.glob("scratch_*.txt"))
    if not files:
        raise SystemExit(f"❌ 找不到 scratch_*.txt：{args.src_dir}")

    seen_keys: set[str] = set()
    rows: list[dict] = []
    stat = Counter()
    bad: list[str] = []

    for f in files:
        op = op_of(f.stem)
        raw = f.read_text(encoding="utf-8", errors="replace").splitlines()
        stat["files"] += 1
        for ln in raw:
            ln = ln.strip()
            if not ln:
                continue
            stat["lines"] += 1
            if args.limit and stat["lines"] > args.limit:
                break
            m = LINE_RE.match(ln)
            if not m:
                stat["跳过-格式不符"] += 1
                bad.append(f"FORMAT\t{f.name}\t{ln[:80]}")
                continue
            expr, reason = m.group("expr").strip(), m.group("reason").strip()
            computed = safe_eval(expr)
            if computed is None:
                stat["跳过-表达式算不出"] += 1
                bad.append(f"EVAL\t{f.name}\t{ln[:80]}")
                continue
            am = ANS_RE.search(reason)
            if not am:
                stat["跳过-无结论"] += 1
                bad.append(f"NOANS\t{f.name}\t{ln[:80]}")
                continue
            claimed = int(am.group(1))
            if claimed != computed:
                stat["跳过-结论与重算不符"] += 1
                bad.append(f"WRONG\t{f.name}\t{expr}= 写{claimed} 实{computed}\t{ln[:100]}")
                continue
            if op in SINGLE_PASS_OPS:
                digits = WRITE_RE.findall(reason)
                if digits:
                    joined = "".join(reversed(digits)).lstrip("0") or "0"
                    if joined != str(computed):
                        stat["跳过-竖式步骤与答案不符"] += 1
                        bad.append(f"STEP\t{f.name}\t{expr}= 拼{digits}→{joined} 实{computed}\t{ln[:100]}")
                        continue
            key = expr
            if key in seen_keys:
                stat["跳过-题面重复"] += 1
                continue
            seen_keys.add(key)
            rows.append({
                "prompt": prompt_of(expr, op, len(rows)),
                "answer": format_answer(reason),
                "tag": "arith_vertical",
                "op": op,
            })
            stat["收下"] += 1
        if args.limit and stat["lines"] > args.limit:
            break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_op = Counter(r["op"] for r in rows)
    print(f"输入 {stat['files']} 个文件 / {stat['lines']:,} 行")
    for k, v in sorted(stat.items()):
        if k.startswith("跳过"):
            print(f"  {k}: {v:,}")
    print(f"收下 {len(rows):,} 条 → {args.out}（{args.out.stat().st_size/1e6:.2f} MB）")
    print("按算子：", dict(sorted(by_op.items())))

    if bad:
        args.bad_report.parent.mkdir(parents=True, exist_ok=True)
        args.bad_report.write_text("\n".join(bad), encoding="utf-8")
        print(f"异常台账 {len(bad):,} 行 → {args.bad_report}")
    if rows:
        print("\n样例：")
        for r in rows[:2]:
            print(r["prompt"].replace("\n", " ⏎ "))
            print(r["answer"])
            print("-" * 40)


if __name__ == "__main__":
    main()
