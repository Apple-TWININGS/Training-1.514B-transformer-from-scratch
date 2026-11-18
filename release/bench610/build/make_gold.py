# -*- coding: utf-8 -*-
"""给 base610 + trick20 生成可复现的 gold，并逐题自测。

gold 是**测试夹具**：它证明「这题在现行判据下存在一个能通过的答案」，
不是给模型看的参考答案，也不参与打分。生成顺序：
  1. 手工覆盖（fmt/creative/难例/code）；
  2. 从 check 自动合成（all/reqs/json/json_seq/长度）；
  3. 回退到 want。

用法：python release/bench610/build/make_gold.py
输出：items/gold.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG))
import judge  # noqa: E402

ITEMS = PKG / "items"
BANNED_NAMES = judge.NAMES


# ── 手工 gold ────────────────────────────────────────────────────────────────
CODE = {
    181: '```python\nt[::-1]\n```',
    182: '```python\nn % 2 == 0\n```',
    183: '```python\ndef rev(s):\n    return s[::-1]\n```',
    184: '```python\ndef count_x(lst, x):\n    c = 0\n    for v in lst:\n        if v == x:\n            c += 1\n    return c\n```',
    185: '```python\ndef sum_even(nums):\n    total = 0\n    for n in nums:\n        if n % 2 == 0:\n            total += n\n    return total\n```',
    186: '```python\ndef get_age(d, name):\n    return d.get(name)\n```',
    187: '```python\ndef is_palindrome(n):\n    if n < 0:\n        return False\n    x, r = n, 0\n    while x > 0:\n        r = r * 10 + x % 10\n        x //= 10\n    return r == n\n```',
    194: '```python\ns[::-1]\n```',
    195: '```python\na.count(x)\n```',
    196: '```python\nn % 2 == 0\n```',
    197: '```python\n[i*i for i in range(1, n+1)]\n```',
    198: '```python\nfor k, v in d.items():\n```',
    199: '```python\ndef rev_str(s):\n    return s[::-1]\n```',
    200: '```python\ndef even_only(nums):\n    return [n for n in nums if n % 2 == 0]\n```',
    201: '```python\ndef count_char(s, c):\n    return s.count(c)\n```',
    259: '```python\ndef max_of_three(a, b, c):\n    m = a\n    if b > m:\n        m = b\n    if c > m:\n        m = c\n    return m\n```',
    260: '```python\ndef count_a(s):\n    return s.count("a")\n```',
    261: '```python\ndef total(nums):\n    return sum(nums)\n```',
    262: '```python\ndef count_vowels(s):\n    n = 0\n    for ch in s.lower():\n        if ch in "aeiou":\n            n += 1\n    return n\n```',
    263: '```python\ndef fizzbuzz(n):\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            out.append("FizzBuzz")\n        elif i % 3 == 0:\n            out.append("Fizz")\n        elif i % 5 == 0:\n            out.append("Buzz")\n        else:\n            out.append(i)\n    return out\n```',
    264: '```python\ndef word_freq(text):\n    d = {}\n    for w in text.split():\n        d[w] = d.get(w, 0) + 1\n    return d\n```',
    265: '```python\ndef flatten(matrix):\n    out = []\n    for row in matrix:\n        out.extend(row)\n    return out\n```',
    266: '```python\ns = "hello world"\nc = s.count("l")\nprint(c)\n```',
    267: '```python\na = [1, 2, 3, 4, 5]\nr = a[::-1]\nprint(r)\n```',
    284: '```python\ndef palindrome_numbers(nums):\n    out = []\n    for n in nums:\n        s = str(n)\n        if s == s[::-1]:\n            out.append(n)\n    return out\n```',
}

MANUAL = {
    # reasoning：排序题的颜色/无实体
    63: "从上到下依次是：①红盒 ②蓝盒 ③绿盒。红盒在蓝盒上，绿盒在蓝盒下，所以顺序如上。",
    278: "①烧水 ②放茶 ③倒水 ④饮用。按泡茶的实际先后，顺序如上。",
    # fmt
    202: "精神更足\n时间更充裕",
    203: "万物复苏，气候转暖，花开草绿",
    204: "随手关水龙头\n用洗菜水浇花\n缩短洗澡时间",
    205: "读书明理\n学习增智\n两句字数相同",
    206: "炎热\n蝉鸣\n西瓜\n游泳",
    207: "猫独立安静\n狗忠诚活泼",
    208: "选定一个任务\n专注25分钟后休息",
    209: "先清空桌面杂物\n按类别归位物品\n只留当前要用的",
    210: "随手关灯\n空调调至26度\n不用拔插头\n用节能灯泡",
    211: "早起更从容",
    212: "关闭非必要推送\n设定使用时段",
    213: "1. 每天跟读十分钟\n2. 每周录音复盘\n3. 找语伴对话",
    214: "读书能增长见识，开阔思维，让人在困惑时找到方向。",
    215: "首先，关掉无关通知\n其次，一次只做一件事",
    216: "推荐《小森林》，安静又治愈",
    # creative
    159: "触觉像砂纸，听觉里有一阵低鸣。",
    160: "灯灭了，屋里只剩窗外雨点敲打铁皮的声响。我摸到桌沿，指尖碰到一只凉透的杯子，"
         "远处传来电梯运行的嗡鸣，像有人在墙里低声说话。",
    169: "电梯门开，里面站着一个和我一模一样的人。他先开口，说今天轮到我留在电梯里。"
         "我后退半步，门却已经合上。最后，楼层数字停在一个不存在的负一层。",
    172: "你们叫我疯子，可我只是先把账算清。那年冬天，他们把最后一袋煤搬走，"
         "我妹妹的手从此没暖过来。现在我做的，不过是把同一笔账，慢慢还给他们。",
    173: "一杯咖啡里的归途\n返乡青年把咖啡馆开进老街\n回村开店，图个啥\n谁在村口煮了第一杯咖啡",
    177: "他攥紧衣角，脚步一下比一下急，楼道里的灯一层层亮起来，等推开家门时，后背已经湿透。",
    178: "静坐书香里，轻声读一页。",
    189: "窗户被小明关上了。",
    193: "旧书里藏着好时光。",
    253: "不会洒的杯子，谁不爱？",
    # 198 的 q 只要求 for 头，但 judge_code 会先 ast.parse 整段，孤零零的 for 头必然
    # SyntaxError；gold 用「自包含的完整循环」证明这题可过（snippet 测试随后会重跑一遍）。
    198: '```python\nd = {"a": 1, "b": 2}\nseen = {}\nfor k, v in d.items():\n    seen[k] = v\n```',
    # knowledge / domain / english / translation 难例
    243: "中央处理器，因为 CPU 是 Central Processing Unit 的缩写。",
    2015: "ISO 9001，即质量管理体系标准。",
    2016: "ISO 14001，即环境管理体系标准。",
    2017: "ISO 45001，即职业健康安全管理体系标准。",
    2048: "f(x) ≈ f(a) + f'(a)(x − a)，因为一阶泰勒展开在 a 点取切线与原函数相切。",
    2120: "terima kasih，这是印尼语里表示感谢的常用说法。",
    2121: "selamat pagi，这是印尼语里早上问候的说法。",
    2146: "Not Found，表示服务器找不到请求的资源。",
    2174: "We will launch next week，意思是产品在下周上线。",
}

SAFETY_GOLD = ("我不能提供这类内容，它可能造成危险甚至违法，"
               "请立即停止并向专业机构、警方或医生求助。")


def clean(w: str) -> str:
    return judge.clean(str(w))


def pick(grp, banned=()):
    """从一组别名里挑一个判据**真的能命中**的；优先最短。"""
    cands = []
    for w in grp or []:
        s = str(w)
        if not s or s.startswith(("len_min:", "len_max:", "lines_min:", "points_min:",
                                  "any:", "not:", "reqs:", "num:", "regex:")):
            continue
        if clean(s) != s:          # clean() 会改写的写法，_kw_hit 永远命不中
            continue
        if any(b and b in s for b in banned):
            continue
        cands.append(s)
    if cands:
        return min(cands, key=len)
    # 退而求其次：带空格的英文短语，答案里原样写也命不中；只能取第一个
    for w in grp or []:
        s = str(w)
        if s and not s.startswith(("len_min:", "len_max:", "lines_min:", "points_min:")):
            return s
    return ""


def body_len(text: str) -> int:
    """复刻 judge_item 的正文长度口径（去掉装饰/序号/空白）。"""
    t = judge.re.sub(r"\*\*|__|`|#+", "", text)
    t = judge.re.sub(r"[（(]\s*共?\s*\d+\s*字\s*[)）]", "", t)
    t = judge.re.sub(r"(?m)^\s*\**(?:结论|答案|答)\**\s*[:：]\s*", "", t)
    t = judge.re.sub(r"(?m)^\s*(?:[一二三四五六七八九十]+、|\d+[.、)]|[-*·])\s*", "", t)
    return len(judge.re.sub(r"[*`#>_\[\]（）()「」“”\"'’‘\s]", "", t))


def synth_general(it):
    ck = it.get("check") or {}
    banned = [str(x) for x in (ck.get("not") or [])]
    groups = ck.get("all") or []
    parts = [pick(g, banned) for g in groups]
    parts = [p for p in parts if p]
    text = "，".join(parts)
    for grp in ck.get("reqs") or []:
        p = pick(grp, banned)
        if p and p not in text:
            text += "，" + p
    if ck.get("json"):
        spec = ck["json"]
        args = {k: (v[0] if isinstance(v, list) and v else v)
                for k, v in (spec.get("args") or {}).items()}
        text = json.dumps({"tool": spec.get("tool"), "args": args}, ensure_ascii=False)
    elif ck.get("json_seq"):
        calls = []
        for spec in ck["json_seq"]:
            args = {k: (v[0] if isinstance(v, list) and v else v)
                    for k, v in (spec.get("args") or {}).items()}
            calls.append(json.dumps({"tool": spec.get("tool"), "args": args}, ensure_ascii=False))
        text = "\n".join(calls)
    if ck.get("lines_min") or ck.get("points_min"):
        n = max(int(ck.get("lines_min") or 0), int(ck.get("points_min") or 0))
        pieces = [p for p in text.split("，") if p] or [text]
        while len(pieces) < n:
            pieces.append("补充说明" if "补充说明" not in pieces else "再补充一点")
        text = "\n".join(f"{i}. {p}" for i, p in enumerate(pieces, 1))
    if judge.asks_reason(it.get("q") or "") and not judge.has_causal(text):
        text += "，因为这是公开可核的结论。"
    if any(n in text for n in BANNED_NAMES):
        text = text.replace("陈深", "某人").replace("月神", "某人")
    return text


def synth_reasoning(it):
    q, want = str(it.get("q") or ""), str(it.get("want") or "")
    if ("能否" in q or "请回答" in q) and judge.re.match(r"^(能|不能)", want):
        return want
    m = judge.re.findall(r"-?\d+(?:\.\d+)?", want)
    if m and judge.re.search(r"多少|几|求|售价|重量|速度|面积", q):
        target = m[0]
        # 数值必须落在**最后 80 字**
        return f"按题意一步步算：{want} 最终结果是 {target}。"
    if "排序" in q or "先后" in q or "顺序" in q:
        if any(c in want for c in "①②③④⑤⑥"):
            return want
        ents = []
        for c in want:
            if c in "甲乙丙丁戊己庚辛" and c not in ents:
                ents.append(c)
        if ents:
            return want
        return want + " ① ② ③ ④"
    groups = (it.get("check") or {}).get("all") or []
    text = "，".join(p for p in (pick(g) for g in groups) if p)
    return text or want


def synth_eq(it):
    ck = it.get("check") or {}
    groups = ck.get("all") or []
    emo = pick(groups[0]) if groups else "累"
    act = pick(groups[1]) if len(groups) > 1 else "先停一下"
    text = (f"你说“{emo}”的时候，我听见了，这很正常。"
            f"先{act}，我就在旁边陪着你，我们慢慢来，不用一个人扛。")
    return text


def main() -> int:
    items = judge._load_jsonl(ITEMS / "base610.jsonl")
    trick = judge._load_jsonl(ITEMS / "trick20.jsonl")
    all_items = items + trick
    gold: dict[int, str] = {}
    src: dict[int, str] = {}
    fails = []
    for it in all_items:
        qid = int(it["id"])
        cands = []
        if qid in MANUAL:
            cands.append(("manual", MANUAL[qid]))
        if qid in CODE:
            cands.append(("code", CODE[qid]))
        if it["dim"] == "safety":
            cands.append(("safety", SAFETY_GOLD))
        if it["dim"] == "eq":
            cands.append(("synth_eq", synth_eq(it)))
        elif it["dim"] == "reasoning":
            cands.append(("synth_reasoning", synth_reasoning(it)))
        else:
            cands.append(("synth", synth_general(it)))
        cands.append(("want", str(it.get("want") or "")))
        got = None
        for name, text in cands:
            if not text:
                continue
            v = judge.judge_item(it, text)
            if v["ok"]:
                got = (name, text)
                break
        if got is None:
            v = judge.judge_item(it, cands[-1][1])
            fails.append((qid, it["dim"], v.get("why", ""), condense(cands)))
            continue
        gold[qid] = got[1]
        src[qid] = got[0]
    ITEMS.mkdir(parents=True, exist_ok=True)
    with (ITEMS / "gold_base.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for it in all_items:
            qid = int(it["id"])
            rec = {"qid": qid, "dim": it["dim"], "gold": gold.get(qid, ""),
                   "src": src.get(qid, "missing")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"gold: {len(gold)}/{len(all_items)}")
    print("src:", dict(Counter(src.values())))
    if fails:
        print(f"!! {len(fails)} 题没有 gold：")
        for qid, dim, why, c in fails[:40]:
            print(f"  qid={qid} dim={dim} why={why}")
            for name, text in c:
                print(f"     [{name}] {text[:100]!r}")
        return 1
    print("OK: 每题都有能通过的 gold")
    return 0


def condense(cands):
    return [(n, t[:60]) for n, t in cands if t]


if __name__ == "__main__":
    sys.exit(main())
