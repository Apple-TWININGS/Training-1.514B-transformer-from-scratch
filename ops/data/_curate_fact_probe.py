#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 `_extract_fact_probe.py` 的候选事实人工筛成 60 道探针 + 20 道对照。

筛选原则
--------
1. 答案 ≥2 字符（1 字符答案用"包含"判分几乎必中，会假阳）。
2. 答案去掉「」『』引号；证据句里该答案只出现 1 次（避免同句多解）。
3. 每题实体不重复（60 题 = 60 个不同实体/条目）。
4. 类型按 20/15/15/6/2/2 分配：别名 / 原名 / 字 / 成立年 / 数值 / 首都。
   别名优先取「简称/全称/旧称」这种唯一性强的，其次「又名/又称/俗称」。
5. 手工去掉语义不对的（乐队/事件的"出生年"、明显错抽）。

输出：docs/bench/fact_probe_120.jsonl（60 语料事实 + 60 610 知识）
      docs/bench/fact_probe_control_20.jsonl（对照：2B 池里有、pilot 切片里没有的 shard）

用法：
    python ops/data/_curate_fact_probe.py --candidates .cache/fact_candidates.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
BENCH610 = REPO / "docs/bench/bench300-v3.json"
OUT_PROBE = REPO / "docs/bench/fact_probe_120.jsonl"
OUT_CONTROL = REPO / "docs/bench/fact_probe_control_20.jsonl"

#: 人工排除（entity + answer）：抽错语义 / 答案会命中常见串 / 生僻字
DROP = {
    ("交工樂隊", "1999年"), ("美軍佔領伊拉克", "2003年"),
    ("王守仁", "雲"), ("洪秀全", "洪日"),
    ("自衛隊", "1954年"),          # 自衛隊前身不同，语义可争
    ("羅素集團", "1994年"),        # 1994 是集团成立，但常与大学联盟混淆
    ("赛普勒斯共和国", "9,251平方公里"),
    ("賽普勒斯共和國", "9,251平方公里"),
    ("阿姆斯特丹", "阿姆斯特丹"),   # 荷兰法定首都是阿姆斯特丹但政府在海牙，题面可争
    ("綿鼠負鼠", "酋鼠𪕨"),        # 𪕨 生僻字，判分不稳
}

#: 人工修订：(entity, attr) → 覆盖字段。理由写在 note 里。
PATCH = {
    ("毛瑟1898年型卡賓槍", "簡稱"): dict(answer="Kar98k", accept=["Kar98k", "K98k"],
                                      note="原文「簡稱Kar98k或K98k」拆成两个 accept"),
    ("白朗寧自動步槍", "簡稱"): dict(answer="BAR", accept=["BAR"], note="去掉误带的冒号"),
    ("共和曆", "簡稱"): dict(answer="法国曆", accept=["法国曆", "法国历", "革命历"],
                            note="原文「法国曆或革命历」拆分"),
    ("香港上海滙豐銀行有限公司", "簡稱"): dict(answer="滙豐", accept=["滙豐", "汇丰"],
                                            note="去掉误带的冒号"),
    ("國際單位制", "简称"): dict(accept=["SI制", "SI"], note="原文「SI制、SI」"),
    ("楔形文字", "又名"): dict(answer="钉头字", accept=["钉头字", "箭头字"],
                              note="原文「钉头字或箭头字」拆分"),
    ("葛丽泰·嘉宝", "本名"): dict(answer="葛麗泰·洛維薩·古斯塔夫松",
                                accept=["葛麗泰·洛維薩·古斯塔夫松", "葛丽泰·洛维萨·古斯塔夫松"],
                                note="答案被 15 字上限截断，补全并加简体变体"),
    ("陳武帝陈霸先", "字"): dict(entity="陈霸先", q="陈霸先的字是什么？",
                                note="实体抽长了，改成规范名"),
    ("千佛山位于中国山东省济南市南郊", "海拔"): dict(entity="千佛山", q="千佛山的海拔约是多少米？",
                                                note="实体抽取把从句并进来了"),
    ("後過程主義考古學", "簡稱"): dict(accept=["後過程考古學", "后过程考古学"],
                                    note="加简体变体"),
    ("耶和華見證人", "簡稱"): dict(accept=["耶證", "耶证"], note="加简体变体"),
    ("廣東外語外貿大學", "簡稱"): dict(accept=["廣外", "广外"], note="加简体变体"),
    ("帛书", "又名"): dict(accept=["繒書", "缯书"], note="加简体变体"),
    ("李時珍", "字"): dict(accept=["東璧", "东璧"], note="加简体变体"),
    ("白居易", "字"): dict(accept=["樂天", "乐天"], note="加简体变体"),
    ("李香琴", "原名"): dict(accept=["李瑞琴"], note="同上，字符一致"),
}


def apply_patches(rows):
    out = []
    for r in rows:
        patch = PATCH.get((r["entity"], r["attr"]))
        if patch:
            r = dict(r)
            r["accept"] = patch.get("accept", r.get("accept") or [r["answer"]])
            r["answer"] = patch.get("answer", r["answer"])
            for k in ("entity", "q"):
                if k in patch:
                    r[k] = patch[k]
        out.append(r)
    return out

#: 类型配额
QUOTA = {"alias": 20, "original_name": 15, "courtesy_name": 15,
         "founded_year": 6, "numeric": 2, "capital": 2}
ALIAS_PREF = ["簡稱", "简称", "全稱", "全称", "舊稱", "旧称", "通稱", "通称",
              "又稱", "又称", "俗稱", "俗称"]


def strip_alias(s: str) -> str:
    return s.strip().strip("「」『』\"'“”‘’").strip()


def load_jsonl(p: pathlib.Path):
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(json.loads(line))
    return out


def normalize(r: dict):
    a = strip_alias(r["answer"]).strip("：:").strip()
    if not a:
        return None
    alts = [x for x in re.split(r"或", a) if x]
    if not alts:
        return None
    a = alts[0]
    if len(a) < 2:
        return None
    if re.search(r"[，。；、（）《》\s「」『』]", a):
        return None
    r = dict(r)
    r["answer"] = a
    r["accept"] = [x for x in alts if len(x) >= 2] or [a]
    if re.fullmatch(r"\d{4}年", a):
        r["accept"] = list({a, a[:-1]} | set(r["accept"]))
    if re.fullmatch(r"[\d,]+(?:\.\d+)?(?:平方公里|平方千米|千米|公里|米)", a):
        r["accept"] = list({a, a.replace(",", "")} | set(r["accept"]))
    if a not in r["evidence"]:
        return None
    if r["evidence"].count(a) != 1:
        return None
    return r


def pick(cands, quota, kind):
    """按类型配额挑，实体去重，别名按优先级排序。"""
    by_type = {}
    for r in cands:
        if r["kind"] != kind:
            continue
        r = normalize(r)
        if not r:
            continue
        if (r["entity"], r["answer"]) in DROP:
            continue
        by_type.setdefault(r["type"], []).append(r)
    picked = []
    used_ent = set()
    for t, n in quota.items():
        items = by_type.get(t, [])
        if t == "alias":
            items.sort(key=lambda r: (ALIAS_PREF.index(r["attr"])
                                      if r["attr"] in ALIAS_PREF else 99,
                                      r["article_offset_token"]))
        else:
            items.sort(key=lambda r: r["article_offset_token"])
        got = 0
        for r in items:
            if got >= n:
                break
            if r["entity"] in used_ent:
                continue
            used_ent.add(r["entity"])
            picked.append(r)
            got += 1
        if got < n:
            print(f"[warn] {kind}/{t}: 只挑到 {got}/{n}", file=sys.stderr)
    return picked


#: 多组 check 里挑三道「各组答案都可独立判对」的题（58 道单组 - 1 道 + 这 3 道 = 60）
MULTI_PICK = [219, 292, 293]   # 曹雪芹 / 马里亚纳海沟 / 猫科
#: 剔除：q295 答案「五线谱」出现在题面里，复读题面就能对，测不出东西
DROP_610 = {295}


def load_610(n=60):
    """取 610 里 dim=knowledge 的题。

    58 道单组 check 全收；多组 check 只补 2 道（MULTI_PICK），
    accept 取所有组并集 —— 这两道的各组答案互相都是同义/别名，不会放宽。
    """
    d = json.loads(BENCH610.read_text(encoding="utf-8"))
    rows = []
    for it in d:
        if it.get("dim") != "knowledge" or it.get("id") in DROP_610:
            continue
        groups = ((it.get("check") or {}).get("all") or [])
        groups = [[a for a in g if isinstance(a, str) and a.strip()] for g in groups]
        groups = [g for g in groups if g]
        if not groups:
            continue
        if len(groups) == 1 or it.get("id") in MULTI_PICK:
            rows.append(dict(dim="knowledge", q=it["q"], answer=groups[0][0],
                             accept=[a for g in groups for a in g],
                             cls=it.get("cls"), src="610-v3", qid=it.get("id")))
    rows.sort(key=lambda r: r["qid"])
    return rows[:n]


def write(items, path: pathlib.Path, prefix: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(items, 1):
            row = {"id": f"{prefix}{i:02d}", "dim": r.get("dim") or "fact",
                   "q": r["q"], "answer": r["answer"],
                   "accept": r.get("accept") or [r["answer"]]}
            for k in ("type", "entity", "attr", "cls", "src", "qid",
                      "evidence", "shard", "article_offset_token"):
                if r.get(k) is not None:
                    row[k] = r[k]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"→ {path} · {len(items)} 题")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=str(REPO / ".cache/fact_candidates.jsonl"))
    a = ap.parse_args()
    cands = load_jsonl(pathlib.Path(a.candidates))
    facts = apply_patches(pick(cands, QUOTA, "probe"))
    controls = apply_patches(pick(cands, {"alias": 6, "original_name": 4, "courtesy_name": 6,
                                          "founded_year": 2, "numeric": 1, "capital": 1},
                                   "control"))
    k610 = load_610(60)
    print(f"语料事实 {len(facts)} · 对照 {len(controls)} · 610 {len(k610)}", file=sys.stderr)
    write(facts, OUT_PROBE, "w")
    #: 610 追加进同一个探针文件，id 用 k01..k60
    with OUT_PROBE.open("a", encoding="utf-8") as f:
        for i, r in enumerate(k610, 1):
            row = {"id": f"k{i:02d}", "dim": r["dim"], "q": r["q"],
                   "answer": r["answer"], "accept": r["accept"],
                   "cls": r.get("cls"), "src": r["src"], "qid": r.get("qid")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = len((OUT_PROBE.read_text(encoding="utf-8").splitlines()))
    print(f"→ {OUT_PROBE} · {n} 题（{len(facts)} 语料事实 + {len(k610)} 610知识）")
    write(controls, OUT_CONTROL, "c")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
