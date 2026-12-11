# -*- coding: utf-8 -*-
"""610 代码维「格式/预算兼容性」模拟（不是模型评测，别误读）。

做法：把 610 里 25 道 code 题的题面，和 `data/sft/code_sft_v2.jsonl` 里最匹配的 SFT 样本配对，
把 SFT 答案按 `max_tok` 截断（用仓库自己的 65k tokenizer），再喂给 **dist/judge_v5 的真判据**
（`judge_code` + docs/bench/code_tests.json 的执行测试）打分。

它回答的问题是：**如果模型照着 SFT 数据的格式与长度作答，这套判据能不能判对**——
即「格式 + token 预算」是否与 610 兼容。它给的是上限估计，不等于训练后的真实分数。

用法：
    python ops/sft/_sim_610_code.py --data data/sft/code_sft_v2.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _code_sft_lib as L  # noqa: E402

ROOT = L.ROOT
BENCH = ROOT / "docs" / "bench" / "bench300-v3.json"
TOK = ROOT / "tokenizer65k" / "tokenizer.json"
JUDGE_DIR = ROOT / "dist" / "judge_v5"
TESTS: dict = {}

#: 25 道 code 题 → 在 SFT 数据里找同名函数/相同关键词
#: (id, 函数名候选, 关键词)  —— 手写映射，避免自动匹配乱点鸳鸯
MAP = {
    181: ([], ["反转", "切片", "[::-1]"]),
    182: ([], ["偶数", "% 2", "取模"]),
    183: (["rev"], ["反转", "逆序"]),
    184: (["count_x"], ["出现次数", "统计"]),
    185: (["sum_even"], ["偶数的和", "偶数"]),
    186: (["get_age"], ["字典", "年龄", "不存在"]),
    187: (["is_palindrome"], ["回文数", "取余"]),
    194: ([], ["反转", "切片"]),
    195: ([], ["统计", "出现次数"]),
    196: ([], ["偶数", "布尔"]),
    197: ([], ["平方", "列表推导式"]),
    198: ([], ["items()", "遍历字典", "键和值"]),
    199: (["rev_str"], ["反转", "逆序"]),
    200: (["even_only"], ["偶数", "筛选"]),
    201: (["count_char"], ["出现次数", "字符"]),
    259: (["max_of_three"], ["最大值", "三个数"]),
    260: (["count_a"], ["统计", "'a'", "出现次数"]),
    261: (["total", "sum_list"], ["列表", "和"]),
    262: (["count_vowels"], ["元音", "大小写"]),
    263: (["fizzbuzz"], ["FizzBuzz", "3 的倍数"]),
    264: (["word_freq"], ["词频", "单词"]),
    265: (["flatten"], ["二维", "展平"]),
    266: ([], ["统计", "print", "字母"]),
    267: ([], ["切片", "反转", "print"]),
    284: (["palindrome_numbers"], ["回文数", "列表"]),
}


def load_tok():
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(TOK))
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] tokenizer 不可用（{exc}），用字符数/1.6 估算 token")
        return None


def ntok(tk, text: str) -> int:
    if tk is None:
        return int(len(text) / 1.6)
    return len(tk.encode(text, add_special_tokens=False).ids)


def truncate(tk, text: str, max_tok: int) -> tuple[str, int]:
    """按 token 截断到 max_tok（模拟 max_tokens 截断）。"""
    if tk is None:
        n = int(max_tok * 1.6)
        return text[:n], ntok(None, text[:n])
    ids = tk.encode(text, add_special_tokens=False).ids
    if len(ids) <= max_tok:
        return text, len(ids)
    return tk.decode(ids[:max_tok]), max_tok


def overlap(a: str, b: str) -> float:
    A = set(re.findall(r"[A-Za-z_]{2,}|[\u4e00-\u9fff]{1,3}", a))
    B = set(re.findall(r"[A-Za-z_]{2,}|[\u4e00-\u9fff]{1,3}", b))
    return len(A & B) / max(1, len(A))


def pick(items: list[dict], names: list[str], kws: list[str], q: str) -> dict | None:
    """优先挑代码里真的定义了判据要求函数名的样本，其次看关键词。"""
    best, best_s = None, 0.0
    for it in items:
        code = it["a"]
        score = 0.0
        for nm in names:
            if re.search(rf"def\s+{re.escape(nm)}\s*\(", code):
                score += 6.0
        score += sum(1.2 for kw in kws if kw in it["q"] or kw in code)
        score += overlap(it["q"], q) * 2
        if score > best_s:
            best, best_s = it, score
    need = 6.0 if names else 2.0
    return best if best_s >= need else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sft" / "code_sft_v2.jsonl"))
    ap.add_argument("--report", default=str(ROOT / ".cache" / "code_sft_v2" / "sim610.json"))
    args = ap.parse_args()

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    code_items = [x for x in bench if x.get("dim") == "code"]
    sft = [json.loads(ln) for ln in Path(args.data).open(encoding="utf-8") if ln.strip()]
    py = [x for x in sft if x["lang"] == "python"
          and not str(x["src"]).endswith("short")]  #: 短答案族不参与"带散文"的模拟
    tk = load_tok()

    sys.path.insert(0, str(JUDGE_DIR))
    from judge import judge_code  # noqa: E402

    global TESTS
    TESTS = json.loads((ROOT / "docs" / "bench" / "code_tests.json").read_text(encoding="utf-8"))

    rows = []
    for it in code_items:
        qid = int(it["id"])
        names, kws = MAP.get(qid, ([], []))
        #: 判据自己规定了函数名（code_tests.json 的 names），用它做检索锚点最准
        spec = TESTS.get(str(qid)) or {}
        if spec.get("names"):
            names = list(spec["names"])
        pick_it = pick(py, names, kws, str(it["q"]))
        rec = {"id": qid, "q": it["q"], "max_tok": it.get("max_tok"),
               "kind": (spec or {}).get("kind", "?"), "need_names": names, "matched": None}
        if pick_it:
            code, used = truncate(tk, pick_it["a"], int(it.get("max_tok") or 400))
            v = judge_code(it, code)
            rec.update({"matched": pick_it["q"][:80], "tokens": used,
                        "ok": v["ok"], "why": v["why"]})
        else:
            rec.update({"ok": False, "why": "SFT 里没有对应样本（无法机械判定，只能靠模型泛化）"})
        rows.append(rec)
        print(f"{qid:>3} max_tok={rec['max_tok']:<4} ok={rec['ok']!s:<5} "
              f"tok={rec.get('tokens', '-'):<4} {rec['why'][:60]}", flush=True)

    ok = sum(1 for r in rows if r["ok"])
    print(f"\n模拟通过 {ok}/{len(rows)}")
    Path(args.report).write_text(json.dumps({"ok": ok, "total": len(rows), "rows": rows},
                                            ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告 {args.report}")


if __name__ == "__main__":
    main()
