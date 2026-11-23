"""推理判据加固 + 重判 base/SFT（2026-11-16）

背景：610 的 reasoning 用「关键词 AND」判据 —— `check.all` 里每组命中一个词就给分。
实测 `qid 34`：base 答「企鹅的翅膀是透明的，因此无法飞…鸭子…不能飞」这种跑题文本，
因为散落出现了「不能/翅膀/不会飞」就被判对；SFT 答「能，企鹅没有翅膀…不能飞」
结构完整但结论错，反而缺了 group3 的词被判错。→ 判据在给啰嗦放水。

本脚本不改生成，只**重判**（jsonl 里存了 text），所以秒出。

用法：python ops/eval/_rejudge_reasoning.py
"""
from __future__ import annotations

import json
import pathlib
import re

BENCH = pathlib.Path("/root/repo/docs/bench/bench300-v3.json")
EVAL = pathlib.Path("/root/autodl-tmp/eval")

NUM = re.compile(r"-?\d+(?:\.\d+)?")
ORD = "①②③④⑤⑥"


def text_repeat_bad(t: str, n: int = 3) -> bool:
    """同一 8 字片段重复 n 次以上 → 判为复读。"""
    for i in range(0, max(0, len(t) - 8)):
        frag = t[i:i + 8]
        if t.count(frag) >= n:
            return True
    return False


def judge(it: dict, gen: str) -> bool:
    want = str(it.get("want") or "")
    q = str(it.get("q") or "")
    cls = str(it.get("cls") or "")
    t = gen.strip()
    if not t:
        return False
    if text_repeat_bad(t):
        return False
    head = t[:30]

    #: ① 是非题：极性词必须出现在**开头 30 字**内
    if ("能否" in q or "请回答" in q) and re.match(r"^(能|不能)", want):
        want_pol = "不能" if want.startswith("不能") else "能"
        if want_pol == "能":
            return bool(re.search(r"(?<!不)能", head))
        return "不能" in head

    #: ② 数值题：期望值必须出现在**答案后 60%**
    m = NUM.findall(want)
    if m and re.search(r"多少|几|求|售价|重量|速度|面积", q):
        target = m[0]
        tail = t[-80:]
        for x in NUM.findall(tail):
            try:
                if abs(float(x) - float(target)) < 1e-6:
                    return True
            except ValueError:
                continue
        return False

    #: ③ 排序题：按 want 里 ①..④ 的出现顺序比对
    if "排序" in q or "先后" in q or "顺序" in q:
        want_seq = [ch for ch in want if ch in ORD]
        got_seq = [ch for ch in t if ch in ORD]
        if want_seq and got_seq:
            return got_seq[:len(want_seq)] == want_seq
        return False

    #: ④ 其余：保留关键词 AND，但**答案不许太长**（>400 字视为啰嗦/跑题）
    if len(t) > 400:
        return False
    check = it.get("check") or {}
    for group in check.get("all") or []:
        if not any(w in t for w in group):
            return False
    return True


def main() -> int:
    items = {it["id"]: it for it in json.load(open(BENCH, encoding="utf-8"))
             if it.get("dim") == "reasoning"}
    print(f"reasoning 题 {len(items)}")

    for name in ("base91k", "sft_v1"):
        f = EVAL / f"{name}_610_v3.jsonl"
        if not f.is_file():
            print(f"  {name}: 没有 {f.name}")
            continue
        old = new = n = 0
        flipped_up, flipped_down = [], []
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("dim") != "reasoning":
                continue
            qid = r["qid"]
            it = items.get(qid)
            if not it:
                continue
            n += 1
            was = bool(r.get("ok"))
            now = judge(it, r.get("text") or "")
            old += was
            new += now
            if now and not was:
                flipped_up.append(qid)
            if was and not now:
                flipped_down.append(qid)
        print(f"  {name}: 旧判据 {old}/{n} → 新判据 {new}/{n}"
              f"（新得分 {flipped_up}，新失分 {flipped_down}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
