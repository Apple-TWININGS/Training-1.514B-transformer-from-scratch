# -*- coding: utf-8 -*-
"""V36 逻辑 RLVR 的规则奖励：SynLogic + Enigmata（2026-12-29）

与 `_rl_reward.py` 同接口：`score_answer(item, text, n_tokens=None) -> dict`
返回 {"reward": 0-1, "correct": bool, "ok": bool, "why": str, "task": str, "judge": str}。

判定口径（全部是规则，无 LLM judge）
------------------------------------
* prompt item 由 `ops/sft/_build_logic_rlvr_pool.py` 生成，字段：
  {id, task, q, gold, source, lang, judge, meta?}
* `gold` 用任务自带 gold（SynLogic：HF 的 `answer`；answer 为空时取官方 metadata 的
  solution / solved_grid。Enigmata：Data/Eval 的 `answer`），仅在 answer 缺失时从官方
  metadata 取规范解（campsite/skyscraper/number_wall/numbrix/star_placement/kukurasu/
  norinori；SynLogic 的 minesweeper 无 gold，不进池）。
* `judge` 指定判定方式（见 JUDGE_KINDS）。`_grpo.py` 训练与 `_eval_logic_rlvr.py` 评测共用本模块，
  因此训练/评测口径一致；gold 自评见 `tests/test_logic_rlvr_reward.py` 与池 summary。

覆盖
----
* SynLogic easy 27/27（arc_agi … zebra_puzzle），hard 34/35（minesweeper 无 gold 跳过）。
* Enigmata-Data 39 类中 27 类（见 ENIG_JUDGE；跳过多解/棋盘模拟类：car_painting,
  checkmate_in_one, eight/fifteen/nine/sixteen_puzzle, full_crosswords, hamiltonian_cycle/path,
  maze, stack_permutation, tic_tac_toe），Enigmata-Eval 另有 FOLIO（label）。
* 多解任务：game24/countdown（Enigmata）与 mathador（SynLogic）用算术表达式规则
  （数字多重集逐一使用 + eval 等于目标，对齐官方 verifier），不比对 reference 表达式。
* math_path 用官方数学路径规则（query_expr 的数字/符号序列不变 + 等式成立）；
  zip/表格类按规范解比对（seq / md_table / pairs_dict / zebra_json）。

奖励 = 0.7*correct + 0.2*format_ok + 0.1*(1-len_pen)（与 `_rl_reward.py` 同结构；
`correct` 才是正确性信号，格式/长度只做 shaping）。
"""
from __future__ import annotations

import ast
import json
import math
import re

# ---------------------------------------------------------------- 任务 → judge 映射
SYN_JUDGE = {
    # easy 27
    "arc_agi": "seq",
    "boolean_expressions": "boolset",
    "buggy_tables": "num",
    "calcudoko": "seq",
    "campsite": "seq",
    "cipher": "exact",
    "cryptarithm": "seq",
    "dyck_language": "exact",
    "dyck_language_errors": "index_or_no",
    "dyck_language_reasoning_errors": "indexset",
    "futoshiki": "seq",
    "math_path": "math_path",
    "mathador": "math_expr",
    "number_wall": "seq",
    "numbrix": "seq",
    "object_properties": "num",
    "operation": "num",
    "skyscraper_puzzle": "seq",
    "space_reasoning": "num",
    "star_placement_puzzle": "star_dict",
    "sudoku": "seq",
    "survo": "seq",
    "time_sequence": "timelist",
    "web_of_lies": "yesno",
    "word_sorting": "wordlist",
    "word_sorting_mistake": "index_or_no",
    "zebra_puzzle": "zebra_json",
    # hard 追加（其余同名任务复用上面的 judge）
    "arrow_maze": "seq",
    "goods_exchange": "pairs_dict",
    "kukurasu": "seq",
    "norinori": "domino_set",
    "object_counting": "num",
    "space_reasoning_tree": "set_words",
    "wordscapes": "seq",
    # minesweeper：SynLogic 版本没有 gold，不进池
}

ENIG_JUDGE = {
    "arc_agi": "seq",
    "big_bench_symbolic": "seq",
    "bigarc": "seq",
    "binario": "seq",
    "campsite": "campsite_board",
    "countdown": "math_expr",
    "crypto_KKA": "alnum_upper",
    "crypto_KPA": "alnum_upper",
    "game24": "math_expr",
    "hitori": "coord_set",
    "kakurasu": "coord_set",
    "knights_and_knaves": "label",
    "light_up": "coord_set",
    "magic_square": "seq",
    "minesweeper": "coord_set",
    "natural_language_navigation": "alnum_upper",
    "pattern_recognition": "seq",
    "skyscraper": "seq",
    "slant": "seq",
    "star_battle": "seq",
    "sudoku": "seq",
    "sudoku2": "seq",
    "sum_skyscraper": "seq",
    "symbol_pattern": "seq",
    "symbolic_hard": "seq",
    "twiddle": "coord_set",
    "zebra_logic": "md_table",
    "FOLIO": "label",
}

JUDGE_KINDS = (
    "seq", "exact", "num", "int", "boolset", "wordlist", "yesno", "timelist",
    "index_or_no", "indexset", "math_expr", "math_path", "star_dict", "domino_set",
    "pairs_dict", "zebra_json", "coord_set", "campsite_board", "md_table",
    "alnum_upper", "set_words", "label",
)

_ARROWS = "←→↑↓↖↗↘↙"
_NEG = "①②③④⑤⑥⑦⑧⑨⑩"


# ---------------------------------------------------------------- 文本抽取
def _brace_extract(s: str, start: int) -> str:
    """s[start] == '{'，返回配对花括号内文本（不含外层）。"""
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1:i]
    return ""


def _all_boxed(s: str) -> list[str]:
    out = []
    for m in re.finditer(r"\\boxed\s*\{", s):
        st = s.find("{", m.start())
        if st >= 0:
            body = _brace_extract(s, st)
            if body:
                out.append(body)
    return out


def extract_candidates(text: str) -> list[str]:
    """从模型回复中按优先级抽取若干“候选最终答案”（去重、保持顺序）。

    1) 最后一个 <answer>…</answer>（SynLogic 官方格式）
    2) 最后一个 \\boxed{…}（部分官方 verifier 格式）
    3) 最后一个 ``` 代码块（Enigmata 官方格式）
    4) “答案/最终答案/Answer/The answer is” 后的同一行
    5) 去掉 <think> 后的正文；全文；最后一行
    """
    t = str(text or "")
    if not t.strip():
        return []
    out: list[str] = []

    tags = re.findall(r"<answer>(.*?)</answer>", t, flags=re.S | re.I)
    for m in reversed(tags):
        out.append(m)

    boxed = _all_boxed(t)
    for m in reversed(boxed):
        out.append(m)

    fences = re.findall(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n?(.*?)```", t, flags=re.S)
    for m in reversed(fences):
        out.append(m)

    lines = re.findall(
        r"(?i)(?:最终答案|答案|the\s+answer\s+is|answer)\s*(?:是|为|is)?\s*[:：]?\s*\**\s*([^\n]+)",
        t,
    )
    for m in reversed(lines):
        out.append(m.strip().strip("*` "))

    body = re.sub(r"<think>.*?</think>", "", t, flags=re.S | re.I)
    low = t.lower()
    if "</think>" in low:
        after = t[low.rfind("</think>") + len("</think>"):]
        out.append(after)
    out.append(body)
    out.append(t)
    last = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if last:
        out.append(last[-1])

    res, seen = [], set()
    for c in out:
        c = str(c or "").strip()
        if not c:
            continue
        key = re.sub(r"\s+", " ", c)
        if key in seen:
            continue
        seen.add(key)
        res.append(c)
    return res[:12]


# ---------------------------------------------------------------- 归一化
def _norm_seq(s: str) -> str:
    """网格/序列比对用：保留字母数字、CJK、箭头、符号，去空格/括号/引号/逗号。"""
    keep_extra = set(_ARROWS + ".-+*=<>\u00b1")
    return "".join(ch.lower() for ch in str(s or "")
                   if ch.isalnum() or "\u4e00" <= ch <= "\u9fff" or ch in keep_extra)


def _norm_alnum(s: str) -> str:
    return "".join(ch.lower() for ch in str(s or "")
                   if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def _norm_text(s: str) -> str:
    return re.sub(r"[\s`\"'“”‘’]+", "", str(s or ""))


def _norm_item(x) -> str:
    return re.sub(r"\s+", "", str(x or "")).strip().lower()


_SPECIAL_NUM = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_FRAC = re.compile(r"([-+]?\d+)\s*/\s*(\d+)")


def _num_of(s: str):
    """从候选文本取最后一个数值（支持 a/b 分数）。"""
    s = str(s or "")
    last = None  # (end_pos, value)
    for m in _SPECIAL_NUM.finditer(s):
        try:
            last = (m.end(), float(m.group(0).replace(",", "")))
        except ValueError:
            continue
    for m in _FRAC.finditer(s):
        try:
            a, b = float(m.group(1)), float(m.group(2))
        except ValueError:
            continue
        if b != 0 and (last is None or m.end() >= last[0]):
            last = (m.end(), a / b)
    return None if last is None else last[1]


def _num_eq(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, 1e-4 * max(1.0, abs(b)))


def _literal(s: str):
    s = str(s or "").strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def _to_int(x):
    try:
        if isinstance(x, bool):
            return None
        if isinstance(x, (int, float)):
            return int(x)
        return int(str(x).strip())
    except Exception:
        return None


_NO_ERR = ("no error", "no errors", "no mistake", "no mistakes", "all correct", "none",
           "无错误", "没有问题", "无问题", "没有错误", "全部正确")


def _is_no_error(c: str) -> bool:
    low = str(c or "").lower()
    if low.strip() in ("no", "无", "否", "none", "no.", "no!"):
        return True
    return any(k in low for k in _NO_ERR)


# ---------------------------------------------------------------- 各 judge
def _j_seq(cands, gold, item):
    g = _norm_seq(gold)
    if not g:
        # 全标点答案（如 cipher 的 [[_~_;/]]、空列表 []）：退化为原文/字面量比对
        gg = _literal(gold)
        for c in cands:
            if _norm_text(c) == _norm_text(gold):
                return True
            cc = _literal(str(c).strip())
            if gg is not None and cc is not None and cc == gg:
                return True
        return False
    return any(_norm_seq(c) == g for c in cands)


def _j_exact(cands, gold, item):
    g = _norm_text(gold)
    if not g:
        return False
    return any(_norm_text(c) == g for c in cands)


def _j_num(cands, gold, item):
    g = _num_of(gold)
    if g is None:
        g = _num_of(str(gold).replace("答案：", "").replace("答案:", ""))
    if g is None:
        return False
    for c in cands:
        v = _num_of(c)
        if v is not None and _num_eq(v, g):
            return True
    return False


def _j_boolset(cands, gold, item):
    g = set(ch.lower() for ch in str(gold) if ch.isascii() and ch.isalpha())
    if not g:
        return False
    for c in cands:
        s = set(ch.lower() for ch in str(c) if ch.isascii() and ch.isalpha())
        if s == g:
            return True
    return False


def _j_wordlist(cands, gold, item):
    def split(s):
        s = str(s or "").replace("，", ",")
        parts = [p.strip() for p in s.split(",")] if "," in s else str(s).split()
        return [p.strip(" .;；`\"'").lower() for p in parts if p.strip(" .;；`\"'")]
    g = split(gold)
    if not g:
        return False
    return any(split(c) == g for c in cands)


_YES = re.compile(r"\b(?:yes|true|truth)\b", re.I)
_NO = re.compile(r"\b(?:no|false|lie|lies)\b", re.I)


def _parse_yesno(s: str) -> list[bool]:
    out = []
    for tok in re.split(r"[,，、;；\n]+", str(s or "")):
        tok = tok.strip()
        if not tok:
            continue
        hit = None
        if _YES.search(tok) or tok in ("是", "真", "对"):
            hit = True
        elif _NO.search(tok) or tok in ("否", "假", "错"):
            hit = False
        elif "是" in tok or "真" in tok:
            hit = True
        elif "否" in tok or "假" in tok:
            hit = False
        if hit is not None:
            out.append(hit)
    return out


def _j_yesno(cands, gold, item):
    g = _parse_yesno(gold)
    if not g:
        return False
    return any(_parse_yesno(c) == g for c in cands)


def _j_timelist(cands, gold, item):
    g = _literal(gold)
    gi = [_to_int(x) for x in g] if isinstance(g, (list, tuple)) else None
    if not gi or any(x is None for x in gi):
        nums = re.findall(r"-?\d+", str(gold))
        gi = [int(x) for x in nums] if nums else None
    if not gi:
        return False
    for c in cands:
        v = _literal(str(c).strip())
        if isinstance(v, (list, tuple)):
            ci = [_to_int(x) for x in v]
            if ci == gi:
                return True
        nums = re.findall(r"-?\d+", str(c))
        if len(nums) >= len(gi) and [int(x) for x in nums[-len(gi):]] == gi:
            return True
    return False


def _j_index_or_no(cands, gold, item):
    gs = str(gold or "").strip().lower()
    g = -1 if gs in ("", "none", "no", "-1") else (int(float(gs)) if re.fullmatch(r"-?\d+(?:\.0+)?", gs) else None)
    if g is None:
        return False
    for c in cands:
        if g == -1 and _is_no_error(c):
            return True
        m = re.findall(r"-?\d+", str(c))
        if m and int(m[-1]) == g:
            return True
    return False


def _j_indexset(cands, gold, item):
    gs = str(gold or "").strip()
    if gs in ("", "none", "None", "no", "No", "-1"):
        g = set()
    else:
        g = set(int(x) for x in re.findall(r"\d+", gs))
    for c in cands:
        if not g and (_is_no_error(c) or str(c).strip() == ""):
            return True
        ci = set(int(x) for x in re.findall(r"\d+", str(c)))
        if ci == g:
            return True
    return False


def _j_math_expr(cands, gold, item):
    """算术表达式规则：数字多重集逐一使用 + 结果等于目标（对齐 Enigmata/SynLogic 官方）。"""
    meta = item.get("meta") or {}
    numbers = [int(x) for x in (meta.get("numbers") or [])]
    target = meta.get("target")
    no_sol = bool(meta.get("no_solution"))
    if target is None or not numbers:
        return False
    target = float(target)
    phrase = str(meta.get("no_solution_phrase") or ("cannot form %s" % (int(target) if target == int(target) else target)))
    for c in cands:
        low = str(c).lower()
        if no_sol:
            if phrase.lower() in low or "cannot form" in low or "无解" in low or "无法" in low:
                return True
            continue
        s = str(c).strip()
        s = re.sub(r"(?i)^the\s+answer\s+is\s*[:：]?\s*", "", s)
        s = s.replace("×", "*").replace("÷", "/").replace("x", "*").replace("X", "*")
        s = s.strip().strip("`").strip()
        # 去掉尾部的 "= 24"
        if "=" in s:
            s = s.rsplit("=", 1)[0].strip()
        if not s or not re.fullmatch(r"[\d\s+\-*/().]+", s):
            continue
        if "**" in s:
            continue
        try:
            val = eval(s, {"__builtins__": {}}, {})  # noqa: S307 字符集已白名单
        except Exception:
            continue
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            continue
        if abs(float(val) - target) > 1e-4 * max(1.0, abs(target)):
            continue
        got = sorted(re.findall(r"\d+", s))
        want = sorted(str(n) for n in numbers)
        if got == want:
            return True
    return False


def _j_math_path(cands, gold, item):
    """SynLogic math_path 官方规则：问号外的数字/运算符序列不变，且等式成立。"""
    meta = item.get("meta") or {}
    query = meta.get("query_expr")
    if not query:
        return any(_norm_text(c) == _norm_text(str(gold)) for c in cands)
    q = re.sub(r"\s+", "", str(query))
    q_nums = [x for x in q if x.isdigit() or x == "?"]
    q_syms = [x for x in q if x in "+-*/%"]
    for c in cands:
        s = re.sub(r"\s+", "", str(c).strip().strip("`"))
        s = s.replace("×", "*").replace("÷", "/")
        if not s:
            continue
        t_nums = [x for x in s if x.isdigit()]
        t_syms = [x for x in s if x in "+-*/%"]
        if len(t_nums) != len(q_nums) or len(t_syms) != len(q_syms):
            continue
        if any(x != "?" and x != y for x, y in zip(q_nums, t_nums)):
            continue
        if t_syms != q_syms:
            continue
        if not re.fullmatch(r"[\d+\-*/%().=?]+", s):
            continue
        try:
            if not eval(s.replace("=", "=="), {"__builtins__": {}}, {}):  # noqa: S307
                continue
        except Exception:
            continue
        return True
    return False


def _coords_of(v) -> list[tuple[int, int]]:
    out = []

    def walk(x):
        if isinstance(x, dict):
            for k in x:
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            if len(x) == 2 and all(isinstance(a, (int, float)) or (isinstance(a, str) and a.strip().lstrip("-").isdigit()) for a in x):
                a, b = _to_int(x[0]), _to_int(x[1])
                if a is not None and b is not None:
                    out.append((a, b))
            else:
                for y in x:
                    walk(y)
    if isinstance(v, (list, tuple, dict)):
        walk(v)
    return out


def _j_star_dict(cands, gold, item):
    g = _literal(gold)
    gset = set(_coords_of(g)) if g is not None else set()
    if not gset:
        return False
    for c in cands:
        v = _literal(str(c).strip())
        if v is None:
            continue
        coords = _coords_of(v)
        if not coords:
            continue
        if set(coords) == gset or set((a - 1, b - 1) for a, b in coords) == gset:
            return True
    return False


def _j_domino_set(cands, gold, item):
    g = _literal(gold)
    def norm(v):
        out = set()
        if not isinstance(v, (list, tuple)):
            return out
        for d in v:
            cs = _coords_of(d)
            if len(cs) == 2:
                out.add(frozenset(cs))
            elif len(cs) == 1:
                out.add(frozenset(cs))
        return out
    gs = norm(g)
    if not gs:
        return False
    for c in cands:
        v = _literal(str(c).strip())
        if v is not None and norm(v) == gs:
            return True
    return False


def _j_coord_set(cands, gold, item):
    g = _literal(gold)
    gs = set(_coords_of(g)) if g is not None else set()
    if not gs:
        return False
    for c in cands:
        v = _literal(str(c).strip())
        if v is None:
            continue
        cs = set(_coords_of(v))
        if cs == gs:
            return True
    return False


def _j_pairs_dict(cands, gold, item):
    def to_dict(v):
        if isinstance(v, dict):
            items = v.items()
        elif isinstance(v, (list, tuple)):
            items = []
            for p in v:
                if isinstance(p, (list, tuple)) and len(p) == 2:
                    items.append((p[0], p[1]))
        else:
            return None
        return {str(k).strip().lower(): str(x).strip().lower() for k, x in items}
    g = to_dict(_literal(gold))
    if not g:
        return False
    for c in cands:
        v = _literal(str(c).strip())
        d = to_dict(v)
        if d is not None and d == g:
            return True
    return False


def _j_zebra_json(cands, gold, item):
    g = _literal(gold)
    gh = [_norm_item(x) for x in (g.get("header") or [])] if isinstance(g, dict) else []
    gr = [tuple(_norm_item(x) for x in row) for row in (g.get("rows") or [])] if isinstance(g, dict) else []
    if not gr:
        return _j_seq(cands, gold, item)
    for c in cands:
        v = _literal(str(c).strip())
        if not isinstance(v, dict):
            continue
        ch = [_norm_item(x) for x in (v.get("header") or [])]
        cr = [tuple(_norm_item(x) for x in row) for row in (v.get("rows") or []) if isinstance(row, (list, tuple))]
        if ch and ch != gh:
            continue
        if sorted(cr) == sorted(gr):
            return True
    return _j_seq(cands, gold, item)


def _j_campsite_board(cands, gold, item):
    def board(s):
        s = str(s or "")
        m = re.search(r"<begin_board>(.*?)<end_board>", s, flags=re.S | re.I)
        if m:
            s = m.group(1)
        rows = []
        for ln in s.replace("\r", "").splitlines():
            ln = ln.strip()
            if not ln or ln.lower().startswith(("final board", "total number", "tents in each", "<begin", "<end", "```")):
                continue
            toks = ln.split()
            if toks and all(all(ch in ".*XTCO_*" or ch.isalnum() for ch in t) for t in toks):
                rows.append(tuple(t.lower() for t in toks))
        return rows
    gb = board(gold)
    if not gb:
        return _j_seq(cands, gold, item)
    for c in cands:
        cb = board(c)
        if cb and cb == gb:
            return True
    return False


def _md_rows(s):
    rows = []
    for ln in str(s or "").splitlines():
        if "|" not in ln:
            continue
        cells = [c.strip().lower() for c in ln.strip().strip("|").split("|")]
        while cells and cells[-1] == "":
            cells.pop()
        while cells and cells[0] == "":
            cells.pop(0)
        if not cells or all(re.fullmatch(r":?-{2,}:?", c) or c == "" for c in cells):
            continue
        rows.append(tuple(cells))
    return rows


def _j_md_table(cands, gold, item):
    gr = _md_rows(gold)
    if not gr:
        return any(_norm_seq(c) == _norm_seq(gold) for c in cands)
    gset = set(gr)
    for c in cands:
        cr = _md_rows(c)
        if cr and set(cr) == gset:
            return True
        # 允许候选带表头/分隔行：只要 gold 各行都在候选里且候选有效行数不过多
        if cr and gset.issubset(set(cr)) and len(set(cr)) <= len(gset) + 1:
            return True
    return False


def _j_alnum_upper(cands, gold, item):
    g = _norm_alnum(gold).upper()
    if not g:
        return False
    return any(_norm_alnum(c).upper() == g for c in cands)


def _j_set_words(cands, gold, item):
    def sp(s):
        s = str(s or "").replace("，", ",")
        return set(x.strip().strip(".").lower() for x in s.split(",") if x.strip().strip("."))
    g = sp(gold)
    if not g:
        return False
    return any(sp(c) == g for c in cands)


def _j_label(cands, gold, item):
    meta = item.get("meta") or {}
    labels = [str(x) for x in (meta.get("labels") or [gold])]
    gl = _norm_alnum(gold)
    for c in cands:
        nc = _norm_alnum(c)
        best = None
        for lab in labels:
            nl = _norm_alnum(lab)
            if nl and nl in nc:
                pos = nc.rfind(nl)
                if best is None or pos > best[0]:
                    best = (pos, nl)
        if best is not None and best[1] == gl:
            return True
        if nc == gl:
            return True
    return False


_JUDGES = {
    "seq": _j_seq, "exact": _j_exact, "num": _j_num, "int": _j_num,
    "boolset": _j_boolset, "wordlist": _j_wordlist, "yesno": _j_yesno,
    "timelist": _j_timelist, "index_or_no": _j_index_or_no, "indexset": _j_indexset,
    "math_expr": _j_math_expr, "math_path": _j_math_path, "star_dict": _j_star_dict,
    "domino_set": _j_domino_set, "pairs_dict": _j_pairs_dict, "zebra_json": _j_zebra_json,
    "coord_set": _j_coord_set, "campsite_board": _j_campsite_board, "md_table": _j_md_table,
    "alnum_upper": _j_alnum_upper, "set_words": _j_set_words, "label": _j_label,
}


# ---------------------------------------------------------------- 对外接口
def task_of(item: dict) -> str:
    return str(item.get("task") or item.get("data_source") or "").replace("val/", "")


def judge_of(item: dict) -> str:
    j = item.get("judge")
    if j in _JUDGES:
        return j
    task = task_of(item)
    src = str(item.get("source") or "")
    if src.startswith("synlogic") or task in SYN_JUDGE:
        if src.startswith("synlogic") or src == "":
            return SYN_JUDGE.get(task, "exact")
    if src.startswith("enigmata") or task in ENIG_JUDGE:
        return ENIG_JUDGE.get(task, "exact")
    return SYN_JUDGE.get(task) or ENIG_JUDGE.get(task) or "exact"


def check_answer(item: dict, text: str) -> tuple[bool, str]:
    """返回 (是否正确, 原因)。正确性判定全部是规则。"""
    j = judge_of(item)
    fn = _JUDGES.get(j)
    gold = item.get("gold", item.get("a", item.get("answer", "")))
    if fn is None:
        return False, "unknown_judge:" + j
    cands = extract_candidates(text)
    if not cands:
        return False, "empty"
    try:
        ok = bool(fn(cands, gold, item))
    except Exception as exc:  # noqa: BLE001
        return False, "judge_error:" + type(exc).__name__
    return ok, ("" if ok else "mismatch:" + j)


def _format_ok(text: str) -> bool:
    t = str(text or "").strip()
    if not t or len(t) > 4000:
        return False
    for k in (64, 32):
        if len(t) >= 2 * k:
            seen = set()
            for i in range(len(t) - k + 1):
                g = t[i:i + k]
                if g in seen:
                    return False
                seen.add(g)
    return True


def score_answer(item: dict, text: str, n_tokens: int | None = None) -> dict:
    """GRPO 奖励：0.7*correct + 0.2*format + 0.1*(1-len_pen)，n_tokens 默认按字符数。"""
    ok, why = check_answer(item, text)
    t = str(text or "")
    ntok = int(n_tokens) if n_tokens is not None else max(1, len(t))
    len_pen = min(1.0, max(0.0, (ntok - 512) / 512.0))
    fmt = 1.0 if _format_ok(t) else 0.0
    reward = 0.7 * (1.0 if ok else 0.0) + 0.2 * fmt + 0.1 * (1.0 - len_pen)
    return {"reward": round(float(reward), 4), "correct": bool(ok), "ok": bool(ok),
            "why": why, "task": task_of(item), "judge": judge_of(item)}


if __name__ == "__main__":
    demo = {"task": "sudoku", "source": "synlogic_easy", "gold": "((1, 2), (3, 4))", "judge": "seq"}
    print(score_answer(demo, "<answer>[[1,2],[3,4]]</answer>"))
    demo2 = {"task": "boolean_expressions", "source": "synlogic_easy", "gold": "A,B,E", "judge": "boolset"}
    print(score_answer(demo2, "答案：A、B、E"))
