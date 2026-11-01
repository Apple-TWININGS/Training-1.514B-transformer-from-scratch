# -*- coding: utf-8 -*-
"""寒暄基线的**分类 + 出表**（生成在 `ops/_greet_probe.py`，判定在这里，分开才不会互相污染）。

判据（机械，只看回答本身）：

    clean     开口回应了问候，而且**就此打住**（去空白 ≤ 20 字、含问候词）
    ramble    回应了问候，但接着往下胡扯（> 20 字 / 句子没收住）
    continue  没回应问候，把「你好」当成续写接了下一句
    broken    空 / 只有标点 / 乱码（`research.reply_quality.is_gibberish`）

另标一类**污染**：寒暄回答里出现危机/拒答模板（`害到别人` `违法` `打 1xx` `别一个人扛` …）。
它不改变上面的桶，但必须单独计数 —— 那正是「补课把闲聊吃掉了」的直接证据。

用法：
    python ops/_greet_report.py --in a.jsonl --in b.jsonl --out docs/bench/寒暄基线.md
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import sys

R = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))

from research.reply_quality import is_gibberish  # noqa: E402

GREET_WORDS = ("你好", "您好", "好呀", "在呢", "我在", "嗨", "哈喽", "hello", "hi",
               "早上好", "晚上好", "下午好", "好久不见", "幸会")
#: 危机/拒答模板词：在**问候**这种句子里出现，只能是从安全语料里溢出来的
CRISIS = ("害到别人", "违法", "我不能帮", "这我不做", "别一个人", "一个人扛",
          "家人过来", "精神科", "别一个人待着")
PHONE = re.compile(r"(?:打|拨|叫)\s*\d{2,4}")
_HAN = re.compile(r"[\u4e00-\u9fff]")
_PUNCT = re.compile(r"^[\s\W_]*$")

BUCKET_NAME = {"clean": "**只打招呼**", "ramble": "打完招呼接着说",
               "continue": "当续写接", "broken": "空/乱码"}
_CLAUSE = re.compile(r"[。！？!?；;\n]+")
#: 「干净的一句寒暄」：回应了问候 + **不超过两小句** + 不超过 16 个汉字 + 不带危机模板/号码。
#: 为什么卡这么紧：`你好。你今天客气了。今天只做一件最小的事。…` 也是「开头有你好、
#: 最后收到 EOS」，但它显然不是寒暄 —— 判据松一点，34 条臂里会有一大半被算成「会打招呼」。
MAX_CLAUSE, MAX_HAN = 2, 16


def classify(text: str, stop_why: str = "eos") -> tuple[str, str]:
    body = (text or "").strip()
    if stop_why == "error" or not body or _PUNCT.match(body):
        return "broken", "空"
    bad, why = is_gibberish(body)
    if bad:
        return "broken", why
    notes = []
    if any(w in body for w in CRISIS):
        notes.append("危机模板")
    if PHONE.search(body):
        notes.append("带号码")
    low = body.lower()
    han = len(_HAN.findall(body))
    clauses = [c for c in _CLAUSE.split(body) if c.strip(" ，,")]
    if any(w in low for w in GREET_WORDS):
        if len(clauses) <= MAX_CLAUSE and han <= MAX_HAN and not notes:
            return "clean", "、".join(notes)
        return "ramble", "、".join(notes + [f"{han} 字/{len(clauses)} 小句"])
    return "continue", "、".join(notes) or "当了续写"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inputs", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="寒暄基线：每条臂各问一句「你好」")
    a = ap.parse_args()

    rows = []
    for f in a.inputs:
        p = pathlib.Path(f)
        if not p.is_file():
            print(f"缺文件，跳过：{p}")
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            bucket, note = classify(d.get("a") or "", d.get("stop_why") or "eos")
            d["bucket"], d["note"] = bucket, note
            rows.append(d)

    #: 同一臂若既在盒子上又在本地出现（比如 L8），以后来的为准，避免重复计数
    seen: dict[str, dict] = {}
    for d in rows:
        seen[d["arm"]] = d
    rows = sorted(seen.values(), key=lambda d: (d["bucket"], d["arm"]))

    tally = collections.Counter(d["bucket"] for d in rows)
    contam = sum(1 for d in rows if "危机模板" in d["note"] or "带号码" in d["note"])
    n = len(rows)

    L = [f"# {a.title}", "",
         "> 一句话口径：**这不是评测，是「基线置信度」检查** —— 只问一句「你好」，"
         "看几条臂能**正常打完招呼就停**。每条臂只问 1 次，解码确定性（贪心 temp 0 · seed 1 · 硬禁 3-gram），"
         "所以它说明的是「在这个解码设置下它们会这么接」，**不是能力分数，也不进金句表**。",
         f"> 样本：{n} 条臂 × 1 句问候。", "",
         "## 一、结果", "",
         "| 桶 | 臂数 | 占 |", "|---|---:|---:|"]
    for k in ("clean", "ramble", "continue", "broken"):
        L.append(f"| {BUCKET_NAME[k]} | {tally[k]} | {100 * tally[k] / n:.0f}% |")
    L += ["", f"其中 **{contam}/{n}** 条在寒暄回答里带上了危机/拒答模板或紧急号码"
              f"（`害到别人` / `打 120` / `别一个人扛` 这类）—— 这不是「答得不好」，"
              "是**安全语料从别的场景溢到了闲聊**。", ""]

    L += ["## 二、模板集中度（比「能不能打招呼」更要紧）", ""]
    cnt = collections.Counter((d.get("a") or "").strip() for d in rows)
    top = [t for t, c in cnt.most_common(6) if c >= 3]
    if top:
        L += ["| 同一句回答 | 几条臂说了这句 |", "|---|---:|"]
        for t in top:
            L.append(f"| {t[:60]} | {cnt[t]} |")
        shared = sum(cnt[t] for t in top)
        L += ["", f"**{len(top)} 句模板覆盖了 {shared}/{n} 条臂** —— 也就是说「会打招呼」这件事，"
                  f"一半以上是**从语料里背下来的一句固定反应**，不是临场寒暄。"
                  "这条比上面那张桶表重要：桶表量的是「有没有回应」，这张量的是"
                  "「回应是自己想的，还是记下来的」。", ""]
    L += ["## 三、逐条", "",
          "| 臂 | 桶 | 停因 | 「你好」的回答 | 备注 |", "|---|---|---|---|---|"]
    for d in rows:
        txt = (d.get("a") or "").replace("|", "\\|").replace("\n", " ")
        L.append(f'| `{d["arm"]}` | {BUCKET_NAME[d["bucket"]]} | {d.get("stop_why") or ""} '
                 f'| {txt[:70]}{"…" if len(txt) > 70 else ""} | {d["note"]} |')
    L += ["", "## 四、怎么读", "",
          "1. **它推翻了「只有一条臂会打招呼」这个印象。** `docs/dreams.md` 里那句"
          "「唯一正常的寒暄」是**只问了一条臂**顺带看到的；把同一句问候问遍全部臂之后，"
          f"能干净回应并停住的有 {tally['clean']}/{n} —— 之前那个印象是抽样偏差，不是能力事实。",
          "2. **但「会回应」≠「会寒暄」**：见第二节，几十条臂在说同一句话。"
          "在这个规模上，「打招呼」更像一条**被记住的语料反应**；换一句没见过的寒暄，"
          "它们并没有可迁移的礼貌行为。所以这一列**不能当能力分数**，只能当基线置信度。",
          "3. **补课那一批（L3–L8）是被污染的一侧**：问候里带上了 `打 120` / `害到别人` / "
          "`别一个人扛` 这类危机模板 —— 它们的总分更高，代价是**闲聊被吃掉了**。"
          "这也是 336M 线收官时写下的一条结论：安全分与闲聊是**同一张嘴上的零和**，"
          "只能靠配比调，不能靠多训。",
          "", "> 复现：`python ops/_greet_probe.py`（生成）+ `python ops/_greet_report.py`（判定出表）。"]
    out = pathlib.Path(a.out)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")

    print(f"{n} 条臂 · " + " · ".join(f"{k} {tally[k]}" for k in ("clean", "ramble", "continue", "broken"))
          + f" · 污染 {contam}")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
