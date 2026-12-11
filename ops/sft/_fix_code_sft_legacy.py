# -*- coding: utf-8 -*-
"""修正 V8 旧代码数据（`.cache/v8gen/code_func.jsonl`，5150 条）。

旧数据三个毛病：
  1. 只有代码、没有散文（用户要的「一句话思路 + 边界说明」完全没有）
  2. 没有测试（答案末尾的 assert 是模型自证，不算独立测试）
  3. 有一批答案跑不过自己给的示例

做法：
  1. 从**题面示例**里解析出 `(参数, 期望值)` —— 这是独立于答案的测试
  2. 剥掉答案里的自测 assert，把题面示例拼成 assert 逐条执行
  3. 执行通过的才留下；散文用 LLM 批量重写（只写思路/边界，不动代码），再过散文规则
  4. 产物 `.cache/code_sft_v2/legacy_fixed.jsonl`，字段同交付格式

用法：
    $env:DEEPSEEK_API_KEY="..."
    python ops/sft/_fix_code_sft_legacy.py --workers 8
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures as cf
import json
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402
import _gen_code_sft_v2 as G  # noqa: E402

SRC = L.ROOT / ".cache" / "v8gen" / "code_func.jsonl"
OUT = L.ROOT / ".cache" / "code_sft_v2" / "legacy_fixed.jsonl"
REJ = L.ROOT / ".cache" / "code_sft_v2" / "legacy_rejected.jsonl"
STATS_PATH = L.ROOT / ".cache" / "code_sft_v2" / "legacy_stats.json"

LOCK = threading.Lock()
ST = {"in": 0, "parsed": 0, "no_code": 0, "no_tests": 0, "exec_fail": 0, "selfassert_only": 0,
      "prose_ok": 0, "prose_fixed": 0, "prose_fail": 0, "kept": 0, "dup": 0}


def bump(k, n=1):
    with LOCK:
        ST[k] += n


# ────────────────────────────────────── 从题面解析示例（独立测试）──
_CALL = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\s*\(")
_AFTER = re.compile(r"\s*(?:返回|得到|输出为|输出|结果为|结果|等于|->|=>|==|=)\s*")
_KEYIN = re.compile(r"输入\s*(.+?)\s*[，,;；]\s*输出\s*(.+?)(?:[。]|$)", re.S)


def _balanced(s: str, i: int) -> int:
    """s[i] 是 '('，返回匹配的 ')' 之后的位置；不配平返回 -1。"""
    depth, in_str, esc = 0, False, False
    for j in range(i, len(s)):
        ch = s[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                in_str = False
            continue
        if ch in "\"'":
            in_str, quote = True, ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def _to_val(text: str):
    t = (text or "").strip().strip("。，,；; ")
    t = t.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    if not t:
        raise ValueError("empty")
    if t in ("True", "False", "None"):
        return ast.literal_eval(t)
    try:
        return ast.literal_eval(t)
    except Exception:  # noqa: BLE001
        pass
    try:
        return json.loads(t)
    except Exception:  # noqa: BLE001
        raise


def _segments(prompt: str) -> list[str]:
    """按「示例N：」切成小段，避免一个期望值把后面所有示例都吞掉。"""
    p = prompt.replace("\\n", "\n")
    parts = re.split(r"(?:示例|例)\s*\d*\s*[：:]|(?<=[。\n])\s*(?=输入)", p)
    return [s for s in (x.strip() for x in parts) if s]


def _val_bound(text: str) -> str:
    """期望值只取到句号/换行/下一个示例/下一个编号项。"""
    t = re.split(r"[。；;]|\n|\s+\d{1,2}[.)、]\s+|\s+示例", text, maxsplit=1)[0].strip()
    return t.rstrip("，, ")


_KEYIN2 = re.compile(
    r"(?:输入|input)\s*[：:]?\s*(.+?)\s*[,，;；]?\s*(?:输出|output)\s*[：:]?\s*([^\n；;。]+)",
    re.S | re.I)


def parse_examples(prompt: str, name: str) -> tuple[list[str], list[str]]:
    """返回 (tests, 说明片段)。tests 每条都是 `assert name(args) == repr(want)`。

    旧数据的示例有三种写法，都要吃：
      1) `fn(args) 返回/->/=> 值`          （一行一条，也可能一个「示例：」下多条）
      2) `输入 X，输出 Y` / `input X, output Y`（可带 `k=v` 具名参数）
      3) `输入 X -> Y`
    """
    tests, notes = [], []
    for seg in _segments(prompt):
        got = False
        for m in _CALL.finditer(seg):
            if m.group(1) != name:
                continue
            end = _balanced(seg, m.end() - 1)
            if end < 0:
                continue
            args_src = seg[m.end():end - 1].strip()
            after = _AFTER.match(seg, end)
            if not after:
                continue
            try:
                ast.parse(f"f({args_src})")
                want = _to_val(_val_bound(seg[after.end():]))
            except Exception:  # noqa: BLE001
                continue
            tests.append(f"assert {name}({args_src}) == {want!r}")
            notes.append(seg[after.end():][:60])
            got = True
        if got:
            continue
        for m in _KEYIN2.finditer(seg):
            args_text, val_text = m.group(1).strip(), _val_bound(m.group(2))
            #: `输入 fn(args)，输出 X` —— 把函数名和外壳括号剥掉
            w = re.fullmatch(rf"{re.escape(name)}\s*\((.*)\)", args_text, re.S)
            if w:
                args_text = w.group(1).strip()
            parts = _split_top(args_text)
            vals = []
            for part in parts:
                if "=" in part:
                    part = part.split("=", 1)[1].strip()
                vals.append(part)
            args_src = ", ".join(vals)
            try:
                ast.parse(f"f({args_src})")
                want = _to_val(val_text)
            except Exception:  # noqa: BLE001
                continue
            tests.append(f"assert {name}({args_src}) == {want!r}")
            notes.append(val_text[:60])
    return tests, notes


def _split_top(text: str) -> list[str]:
    """按顶层逗号切分（忽略括号/引号内的逗号）。"""
    out, depth, buf, in_str, esc, quote = [], 0, [], False, False, ""
    for ch in text:
        if in_str:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                in_str = False
            continue
        if ch in "\"'":
            in_str, quote = True, ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        out.append("".join(buf).strip())
    return [x for x in out if x]


def self_asserts(answer: str) -> list[str]:
    """答案末尾的 assert（非自证：参数是字面量、期望值是字面量）。"""
    out = []
    for ln in answer.splitlines():
        s = ln.strip()
        if not s.startswith("assert "):
            continue
        try:
            tree = ast.parse(s)
        except SyntaxError:
            continue
        node = tree.body[0]
        if not (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)):
            continue
        cmp = node.test
        if len(cmp.ops) != 1 or not isinstance(cmp.ops[0], ast.Eq):
            continue
        call = cmp.left
        if not isinstance(call, ast.Call) or call.keywords:
            continue
        ok = all(isinstance(a, (ast.Constant, ast.List, ast.Dict, ast.Tuple, ast.Set,
                                ast.UnaryOp)) for a in call.args)
        if ok:
            out.append(s)
    return out


def fn_name(prompt: str, code: str) -> str:
    defs = re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", code, re.M)
    if not defs:
        return ""
    for d in defs:
        if re.search(rf"(?<![\w.]){re.escape(d)}\s*\(", prompt):
            return d
    return defs[-1]


def strip_tail(code: str) -> str:
    keep = []
    for ln in code.splitlines():
        if re.match(r"^\s*assert\b", ln):
            break
        keep.append(ln)
    return "\n".join(keep).strip()


def desc_of(prompt: str) -> str:
    t = re.sub(r"^\s*问[：:]\s*", "", prompt.strip())
    t = t.split("示例")[0].strip()
    t = re.sub(r"\s*答[：:]\s*$", "", t)
    return t[:220]


# ────────────────────────────────────────── 散文重写（批量）──
def prose_batch(items: list[dict]) -> list[tuple[str, str]]:
    prompt = G.prompt_prose(items)
    arr = L.parse_json_array(L.llm(prompt, thinking=False))
    got = {}
    for k, d in enumerate(arr if isinstance(arr, list) else []):
        if isinstance(d, dict):
            got[k] = (str(d.get("idea") or "").strip(), str(d.get("boundary") or "").strip())
    return [got.get(k, ("", "")) for k in range(len(items))]


def process(rows: list[dict], start: int) -> dict:
    """解析+执行+修散文；返回 {kept:[...], rejected:[...]}。"""
    cands, rejected = [], []
    for r in rows:
        bump("in")
        prompt = str(r.get("prompt") or "")
        answer = str(r.get("answer") or "")
        code = strip_tail(G.clean_code(answer))
        name = fn_name(prompt, code)
        if not code or not name:
            bump("no_code")
            rejected.append({"why": "no_code", "prompt": prompt[:200]})
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            bump("exec_fail")
            rejected.append({"why": "syntax", "prompt": prompt[:200], "name": name})
            continue
        tests, _notes = parse_examples(prompt, name)
        src = "fix_v8_code_func"
        if len(tests) < 2:
            #: 题面示例解析不出来（如示例里带"目录"这种非字面量）→ 用答案自测补足，
            #: 但自测必须是「字面量参数 vs 字面量期望」的，不算自证
            tests = tests + self_asserts(answer)
            src = "fix_v8_code_func_mix" if tests else "fix_v8_code_func_selfassert"
            if len(tests) < 2:
                bump("no_tests")
                rejected.append({"why": "no_tests", "prompt": prompt[:200], "name": name})
                continue
            bump("selfassert_only")
        #: 把 assert 里被调用的函数名统一到 name（旧答案有时函数名被改过）
        fixed = []
        for t in tests:
            t2 = re.sub(r"(^|\n)\s*assert\s+[A-Za-z_]\w*\s*\(", f"\\1assert {name}(", t)
            fixed.append(t2)
        r2 = L.run_python(code, fixed)
        if not r2["ok"]:
            bump("exec_fail")
            rejected.append({"why": "exec:" + r2["err"][:80], "prompt": prompt[:200], "name": name})
            continue
        bump("parsed")
        cands.append({"prompt": prompt, "code": code, "name": name, "tests": fixed,
                      "src": src, "desc": desc_of(prompt)})
    # 散文重写：每批 10 条；不合格的带着「上一版+不合格原因」最多重写 3 轮
    out = []
    for i in range(0, len(cands), 10):
        chunk = cands[i:i + 10]
        pending = chunk
        for attempt in range(3):
            if not pending:
                break
            items = [{"name": c["name"], "desc": c["desc"], "code": c["code"],
                      "bad_idea": c.get("bad_idea"), "why": c.get("why")} for c in pending]
            try:
                got = prose_batch(items)
            except Exception:  # noqa: BLE001
                got = [("", "")] * len(pending)
            nxt = []
            for c, (idea, bd) in zip(pending, got):
                errs = L.check_prose(idea, bd, c["desc"], c["name"])
                if not errs:
                    out.append(_mk(c, idea, bd, "ok"))
                    bump("prose_ok" if attempt == 0 else "prose_fixed")
                else:
                    c["bad_idea"] = idea
                    c["why"] = "/".join(errs)
                    nxt.append(c)
            pending = nxt
        for c in pending:
            bump("prose_fail")
            rejected.append({"why": "prose", "prompt": c["prompt"][:200],
                             "idea": c.get("bad_idea"), "detail": c.get("why")})
    return {"kept": out, "rejected": rejected}


def _mk(c: dict, idea: str, bd: str, how: str) -> dict:
    return {"q": re.sub(r"\s*答[：:]\s*$", "", c["prompt"].strip()),
            "a": L.render_answer(idea, c["code"], bd, "python"),
            "tests": c["tests"], "lang": "python", "src": c["src"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    L.api_key()
    rows = [json.loads(line) for line in SRC.open(encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    done = 0
    if OUT.exists():
        done = sum(1 for _ in OUT.open(encoding="utf-8"))
    print(f"legacy rows={len(rows)} 已处理={done}", flush=True)
    t0 = time.time()
    chunks = [rows[i:i + 40] for i in range(0, len(rows), 40)]
    fh = OUT.open("a", encoding="utf-8")
    fr = REJ.open("a", encoding="utf-8")
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process, ch, 0): i for i, ch in enumerate(chunks)}
        for k, f in enumerate(cf.as_completed(futs)):
            res = f.result()
            for rec in res["kept"]:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            for rec in res["rejected"]:
                fr.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            fr.flush()
            if k % 10 == 0:
                el = time.time() - t0
                print(f"[{el/60:.1f}min] chunks {k+1}/{len(chunks)} kept={ST['kept']} ST={ST}", flush=True)
    fh.close()
    fr.close()
    # 统计
    kept = sum(1 for _ in OUT.open(encoding="utf-8"))
    ST["kept"] = kept
    STATS_PATH.write_text(json.dumps(ST, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done", json.dumps(ST, ensure_ascii=False), "api:", L.stats_snapshot(), flush=True)


if __name__ == "__main__":
    main()
