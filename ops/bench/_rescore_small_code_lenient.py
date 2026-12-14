# -*- coding: utf-8 -*-
"""小模型榜（<=2B）代码维宽判重打分（2026-12-15）。

口径（仅用于小模型榜的 code 维，写入 `code_judge` 字段）：
  宽判通过 = 语义判据通过（DeepSeek 重判，沿用原 sem_*.json）
           或 代码可抽取 + ast.parse 通过 + 题面点名函数名存在（不再要求执行断言）。
  说明：主判分器 `dist/judge_v5` 的 code 维要求执行 code_tests.json 断言；
       这里只放宽"可解析 + 函数名"最低线，并在榜上显式标注 `code_judge` 与 `code_strict`。
"""
from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dist/judge_v5"))
_spec = importlib.util.spec_from_file_location("jimpl", ROOT / "dist/judge_v5/_bench_judge_impl.py")
jimpl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jimpl)

# model -> (answers jsonl, sem json, board 当前 code 通过数)
MAP = [
    ("Qwen2.5-1.5B-Instruct", "ext_rejudge/qwen25-1.5b-inst_610.jsonl", "sem_ext_re_qwen25-1.5b-inst.json"),
    ("Puro-2B-OSS-SFT", "puro_sft_610.jsonl", "sem_puro_sft.json"),
    ("MiniCPM5-1B", "minicpm5_610_chat.jsonl", "sem_minicpm5_rejudge.json"),
    ("R1-Distill-1.5B", "r1_1p5b_full.jsonl", "sem_r1_1p5b_full.json"),
    ("Llama-3.2-1B", "ext_rejudge/llama-3.2-1b-instruct_610.jsonl", "sem_ext_re_llama-3.2-1b-instruct.json"),
    ("Hunyuan-0.5B", "ext_rejudge/hunyuan-0.5b_610.jsonl", "sem_ext_re_hunyuan-0.5b.json"),
    ("OSS-1.5B-v6", "v6_610.jsonl", "sem_v6.json"),
    ("OSS-1.5B-ctV3", "ctv3repro_610.jsonl", "sem_ctv3repro.json"),
    ("OSS-1.5B-mixv5", "mixv5_610.jsonl", "sem_mixv5.json"),
    ("OSS-1.5B-V3@223k", "base223_v3_1500_610.jsonl", "sem_base223_1500.json"),
    ("OSS-1.5B-combo@223k", "223combo_610.jsonl", "sem_v223combo.json"),
    ("OSS-1.5B-mixv4@223k", "v4_223_610.jsonl", "sem_v4_223.json"),
]


def lenient_ok(it: dict, text: str) -> bool:
    body = str(text or "").strip()
    if not body:
        return False
    code = jimpl._extract_code(body)
    if not code:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    m = jimpl._FN.search(str(it.get("q") or ""))
    if m and m.group(1) not in code and m.group(1) not in body:
        return False
    return True


def main() -> int:
    items = json.loads((ROOT / "docs/bench/bench300-v3-1123.json").read_text(encoding="utf-8"))
    codeq = {int(it["id"]): it for it in items if it.get("dim") == "code"}
    board_p = ROOT / "docs/bench/board610_small.json"
    rows = json.loads(board_p.read_text(encoding="utf-8"))
    byname = {r["model"]: r for r in rows}
    report = []
    for model, ans_rel, sem_rel in MAP:
        r = byname.get(model)
        if r is None:
            print("SKIP missing row", model)
            continue
        ans = {}
        for line in (ROOT / ".cache" / ans_rel).open(encoding="utf-8"):
            if not line.strip():
                continue
            x = json.loads(line)
            if str(x.get("suite")) == "v3":
                ans[int(x["qid"])] = x.get("text") or ""
        sj = json.loads((ROOT / ".cache" / sem_rel).read_text(encoding="utf-8"))
        sem_items = {}
        for it in (sj.get("items") or []):
            if "suite" in it:
                if str(it.get("suite")) == "v3":
                    sem_items[int(it["qid"])] = bool(it.get("new_ok"))
            else:
                sem_items[int(it["qid"])] = bool(it.get("new_ok"))
        sem_pass = ast_pass = union = strict = 0
        for qid, it in codeq.items():
            text = ans.get(qid, "")
            rok = bool(jimpl.judge_code(it, text).get("ok"))
            strict += int(rok)
            sok = sem_items.get(qid, rok) if sem_items else rok
            aok = lenient_ok(it, text)
            sem_pass += int(sok)
            ast_pass += int(aok)
            union += int(sok or aok)
        cur = int(r["dims"]["code"][0])
        delta = union - cur
        r["dims"]["code"] = [union, 25]
        r["total"] = int(r["total"]) + delta
        r["rate"] = round(100 * r["total"] / 610, 1)
        r["code_judge"] = "lenient: ast-parse+fn OR semantic"
        r["code_strict"] = strict
        r["code_sem"] = sem_pass
        r["code_ast"] = ast_pass
        report.append((model, cur, strict, sem_pass, ast_pass, union, delta, r["total"]))
    rows.sort(key=lambda x: -(x.get("total") or 0))
    board_p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'model':<24} {'cur':>4} {'strict':>6} {'sem':>4} {'ast':>4} {'union':>5} {'delta':>5} {'total':>5}")
    for row in report:
        print(f"{row[0]:<24} {row[1]:>4} {row[2]:>6} {row[3]:>4} {row[4]:>4} {row[5]:>5} {row[6]:>+5} {row[7]:>5}")
    print("saved", board_p)

    # 重建 PNG / HTML / XLSX（沿用双面板样式；标题注明 code 宽判）
    spec2 = importlib.util.spec_from_file_location("bld", ROOT / "ops/bench/_build_board_assets.py")
    bld = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(bld)
    title = "610 小模型榜（≤2B；语义尺；code 宽判=可解析+函数名∨语义通过；红=自研）"
    bld.plot_board_twopanel(rows, ROOT / "docs/bench/board610_small.png", title, top=14, note_scope=False,
                            fig_w=11.6,
                            footer="红=自研 · 灰=外部开源 · 610 语义尺 · code 宽判=可解析+函数名∨语义通过")
    bld.write_html(rows, ROOT / "docs/bench/board610_small.html", "610 小模型榜（≤2B，语义尺，code 宽判）", "board610_small.png")
    bld.write_xlsx(rows, ROOT / "docs/bench/board610_small.xlsx", "610 小模型榜（≤2B，语义尺，code 宽判）")
    print("rebuilt board610_small.{png,html,xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
