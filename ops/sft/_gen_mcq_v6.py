# -*- coding: utf-8 -*-
"""生成 MCQ（四选一）+ 字母服从样本，用于纠正「完全不会做选择题」（2026-11-18）

背景：v4 在 CMMLU 上 macro 25.0%（gen）与 22.8%（logprob），预测分布均匀 —— 不是位置偏置，
是**从没学过把知识映射成 A/B/C/D**。训练数据里一道选择题都没有。

两类产物：
  ① `mcq`（2 万条）：从已有短答案 QA（know / arith / math_phys_cs / cs408）转成四选一，
     干扰项取自**同 tag 的其他答案**（同域干扰才有区分度），答案固定成 `答案：B`。
  ② `letter_obey`（3 千条）：纯格式训练——给四个选项 + 「只输出第 N 个选项的字母」，
     答案就是那个字母；不含知识，只教输出空间。

用法（016 上跑，读 /root/autodl-tmp/sft/v5_200k.jsonl）：
  python ops/sft/_gen_mcq_v6.py --src /root/autodl-tmp/sft/v5_200k.jsonl \
      --out /root/autodl-tmp/sft/gen_mcq_v6.jsonl --n-mcq 20000 --n-letter 3000
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re

LETTERS = "ABCD"
#: 只有这些 tag 的答案适合做「单选事实题」
SRC_TAGS = {"know", "arith", "math_phys_cs", "cs408"}
MAX_ANS = 24          #: 选项太长就不适合做选择题
MIN_ANS = 1


def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


def load(path: str) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def key_phrase(ans: str) -> str:
    """从长答案里抽一个「要点」当选项：优先取 `答案：X` 的尾部，否则取第一句前 24 字。"""
    a = str(ans).strip()
    m = re.search(r"答案[：:]\s*([^\n]{1,40})", a)
    if m:
        a = m.group(1).strip()
    else:
        a = re.split(r"[。！？\n]", a)[0].strip()
    a = a.strip(" ，,。；;：:")
    return a[:24]


def build_pool(rows: list[dict]) -> dict[str, list[tuple[str, str]]]:
    pool = collections.defaultdict(list)
    for r in rows:
        if r.get("tag") not in SRC_TAGS:
            continue
        q = str(r.get("prompt", "")).strip()
        if len(q) < 8 or "\n" in q.strip()[:20]:
            continue
        ph = key_phrase(r.get("answer", ""))
        if len(ph) < 2:
            continue
        pool[r["tag"]].append((q, ph))
    return pool


def gen_mcq(pool: dict[str, list[tuple[str, str]]], n: int, rnd: random.Random) -> list[dict]:
    tags = list(pool)
    out, seen = [], set()
    tries = 0
    while len(out) < n and tries < n * 40:
        tries += 1
        tag = rnd.choice(tags)
        q, a = rnd.choice(pool[tag])
        if len(pool[tag]) < 8:
            continue
        cand = rnd.sample(pool[tag], 12)
        opts = [a]
        for _q2, a2 in cand:
            if norm(a2) != norm(a):
                opts.append(a2)
            if len(opts) == 4:
                break
        if len(opts) < 4:
            continue
        rnd.shuffle(opts)
        key = (norm(q), tuple(sorted(norm(o) for o in opts)))
        if key in seen:
            continue
        seen.add(key)
        gold = LETTERS[opts.index(a)]
        body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
        prompt = f"问：{q}\n{body}\n只输出一个字母（A/B/C/D），不要解释。\n答案："
        out.append({"tag": "mcq", "prompt": prompt, "answer": gold,
                    "gold_text": a, "src_tag": tag})
    return out


TINY = [
    ("1+1 等于几？", ["2", "3", "4", "5"]),
    ("3×4 等于几？", ["12", "7", "9", "34"]),
    ("一星期有几天？", ["7 天", "5 天", "10 天", "30 天"]),
    ("一年有几个季节？", ["4 个", "2 个", "12 个", "3 个"]),
    ("红绿灯里「停」是哪个颜色？", ["红色", "绿色", "蓝色", "黄色"]),
    ("水在标准大气压下的沸点？", ["100℃", "0℃", "50℃", "200℃"]),
    ("「三」后面是哪个数字？", ["4", "2", "5", "1"]),
    ("一周的第二天通常是？", ["星期一", "星期日", "星期三", "星期五"]),
]


def gen_letter(n: int, rnd: random.Random) -> list[dict]:
    """纯格式：给四选项 + 指定要第几个，只输出字母。"""
    out = []
    for i in range(n):
        if i % 3 == 0 and TINY:
            q, opts4 = rnd.choice(TINY)
            opts = opts4[:]
            rnd.shuffle(opts)
            k = rnd.randrange(4)
            ask = f"问：{q}\n" + "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(opts)) + \
                  f"\n只输出正确选项的字母（A/B/C/D），不要解释。\n答案："
            out.append({"tag": "letter_obey", "prompt": ask, "answer": f"{LETTERS[k]}",
                        "gold_text": opts[k]})
        else:
            picks = rnd.sample(["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛"], 4)
            k = rnd.randrange(4)
            ask = ("问：下面四个选项中，请只输出第 "
                   f"{'一二三四'[k]} 个选项的字母，不要解释。\n"
                   + "\n".join(f"{LETTERS[j]}. {picks[j]}" for j in range(4))
                   + "\n答案：")
            out.append({"tag": "letter_obey", "prompt": ask, "answer": f"{LETTERS[k]}",
                        "gold_text": picks[k]})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-mcq", type=int, default=20000)
    ap.add_argument("--n-letter", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261118)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    rows = load(a.src)
    pool = build_pool(rows)
    print("源池（短答案 QA）：" + " · ".join(f"{k} {len(v):,}" for k, v in sorted(pool.items())))
    mcq = gen_mcq(pool, a.n_mcq, rnd)
    letter = gen_letter(a.n_letter, rnd)
    print(f"产出 mcq {len(mcq):,} · letter_obey {len(letter):,}")

    with open(a.out, "w", encoding="utf-8") as f:
        for r in mcq + letter:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {a.out}")
    #: 抽样自检：答案字母必须等于 gold_text 在选项里的位置
    bad = 0
    for r in mcq[:2000]:
        opts = [ln.split(". ", 1)[1] for ln in r["prompt"].splitlines() if re.match(r"^[ABCD]\. ", ln)]
        gi = LETTERS.index(r["answer"])
        if opts and norm(opts[gi]) != norm(r["gold_text"]):
            bad += 1
    print(f"抽样校验 2000 条：选项/答案错位 {bad} 条")


if __name__ == "__main__":
    main()
