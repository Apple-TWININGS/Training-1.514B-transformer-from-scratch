# -*- coding: utf-8 -*-
"""Audit the story/creative SFT data chain (2026-12-30).

Reads the local copies under .cache/qwen_data:
  v44_story_mix.jsonl                    V44 story mix (pre name-dropout)
  v44d_complete_name_dropout_domain.jsonl V44d complete-story domain (name dropped)
  v44d_mix.jsonl                         V44d train mix
  qwen_e2_chenshen.jsonl                 Qwen e2 story LoRA data
  qwen_e3_ai_human_comedy.jsonl          Qwen e3 comedy LoRA data
  e_story_all.jsonl, mix_v7d_story_focus.jsonl   raw E-drive / v7d sources
and writes .cache/qwen_data/story_sft_audit.json plus a readable console report.
"""
from __future__ import annotations

import collections
import json
import pathlib
import re
import statistics

QD = pathlib.Path(__file__).resolve().parents[2] / ".cache" / "qwen_data"

FULL_TAGS = {"story_letter", "creative_story", "fiction_short", "extra_story", "v7d_humor_story", "fiction_long", "v7d_story_long"}
KNOWN = ["老周", "周叔", "周医生", "周老师", "陈默", "林晚", "陈深", "夜神月", "老姚", "老板", "L总",
         "陈远之", "周舟", "赵远", "赵鹏", "林昭", "顾影", "陈晨", "周明远", "周建国", "老陈", "老李", "老张", "老王", "老刘"]
LAO_STOP = {"老太", "老头", "老板", "老师", "老乡", "老家", "老婆", "老公", "老鼠", "老虎", "老实", "老爷",
            "老远", "老早", "老练", "老百姓", "老规矩", "老样子", "老毛病", "老地方", "老照片", "老朋友",
            "老同学", "老两口", "老一辈", "老字号", "老屋", "老街", "老宅", "老头儿", "老太太", "老师傅",
            "老周", "老陈", "老李", "老张", "老王", "老刘", "老赵", "老孙", "老吴", "老马", "老郑", "老谢",
            "老魏", "老韩", "老黄", "老顾", "老许", "老宋", "老高", "老钱", "老何", "老秦", "老白", "老杨",
            "老唐", "老钟", "老任", "老石", "老郭", "老徐", "老孟", "老姚", "老余", "老程", "老蒋", "老沈",
            "老陆", "老夏", "老方", "老邓", "老冯", "老曾", "老彭", "老吕", "老苏", "老卢", "老蔡", "老贾",
            "老丁", "老戴", "老崔", "老叶", "老程", "老潘", "老袁", "老于", "老董", "老江", "老余"}
LAO_RE = re.compile(r"老[\u4e00-\u9fff]")
XIAO_STOP = {"小时", "小说", "小心", "小区", "小组", "小学", "小孩", "小城", "小镇", "小店", "小摊", "小屋",
             "小巷", "小院", "小楼", "小路", "小河", "小山", "小雨", "小雪", "小风", "小猫", "小狗", "小鸟",
             "小事", "小生意", "小伙子", "小姑娘", "小分队", "小号", "小票", "小费", "小本", "小窗", "小说家",
             "小事儿", "小曲", "小提琴", "小卖部", "小吃", "小菜", "小炒", "小碗", "小格子", "小字", "小报", "小字辈"}
XIAO_RE = re.compile(r"小[\u4e00-\u9fff]")


def load(p):
    rows = []
    for line in p.open(encoding="utf-8"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pct(a, n):
    return round(a / max(1, n) * 100, 1)


def q(vals, frac):
    if not vals:
        return 0
    return sorted(vals)[min(len(vals) - 1, int(frac * len(vals)))]


def base_stats(rows, label):
    pa = {str(r.get("prompt", "")) + "\x00" + str(r.get("answer", "")) for r in rows}
    ans = {str(r.get("answer", "")) for r in rows}
    alens = [len(str(r.get("answer", ""))) for r in rows]
    plens = [len(str(r.get("prompt", ""))) for r in rows]
    tags = collections.Counter(str(r.get("tag", "")) for r in rows)
    ret = {
        "label": label,
        "rows": len(rows),
        "unique_prompt_answer": len(pa),
        "unique_answers": len(ans),
        "duplicate_rows": len(rows) - len(pa),
        "answer_chars_p10": q(alens, .1), "answer_chars_p50": round(statistics.median(alens)), "answer_chars_p90": q(alens, .9),
        "answer_chars_max": max(alens) if alens else 0,
        "prompt_chars_p50": round(statistics.median(plens)), "prompt_chars_max": max(plens) if plens else 0,
        "tags": dict(tags.most_common()),
    }
    return ret


def name_stats(rows):
    """Occurrences/row coverage of curated names in the ANSWER; plus free 老X. """
    out = {"known_rows": {}, "known_occ": {}, "lao_top": {}, "xiao_top": {}}
    lao = collections.Counter()
    xiao = collections.Counter()
    for r in rows:
        a = str(r.get("answer", ""))
        for k in KNOWN:
            c = a.count(k)
            if c:
                out["known_occ"][k] = out["known_occ"].get(k, 0) + c
                out["known_rows"][k] = out["known_rows"].get(k, 0) + 1
        lao.update(x for x in LAO_RE.findall(a) if x not in LAO_STOP)
        xiao.update(x for x in XIAO_RE.findall(a) if x not in XIAO_STOP)
    out["lao_top"] = dict(lao.most_common(12))
    out["xiao_top"] = dict(xiao.most_common(10))
    return out


def hygiene(rows):
    d = collections.Counter()
    for r in rows:
        p, a = str(r.get("prompt", "")), str(r.get("answer", ""))
        if not a.strip():
            d["answer_empty"] += 1
        if len(a) < 80:
            d["answer_lt80"] += 1
        if len(a) > 3200:
            d["answer_gt3200"] += 1
        if "问：" in p or "答：" in p:
            d["prompt_qa_template"] += 1
        if "类型：" in p or "story_letter" in p or "story60" in p:
            d["prompt_type_artifact"] += 1
        if "标题：《story》" in p or "标题：《《" in p:
            d["prompt_bad_title"] += 1
        if re.search(r"SFT|JSONL|25组|只输出|写25组", p):
            d["prompt_meta_leak"] += 1
        if a.lstrip().startswith(("答：", "答:")):
            d["answer_starts_da"] += 1
        if re.search(r"^亲爱的|^致[：:]|^展信佳|此致|敬礼", a):
            d["answer_letter_like"] += 1
        if re.search(r"（未完|待续|下一章见|点击|下方链接|全文完|完结\)", a):
            d["answer_meta_or_serial"] += 1
        if not re.search(r"[。！？!?….…\"”’'」』》】）)\]）]\s*$", a):
            d["answer_no_end_punct"] += 1
    return dict(d)


def main() -> int:
    report = {}
    datasets = [
        ("v44_story_mix", "v44_story_mix.jsonl"),
        ("v44d_domain", "v44d_complete_name_dropout_domain.jsonl"),
        ("v44d_mix", "v44d_mix.jsonl"),
        ("qwen_e2", "qwen_e2_chenshen.jsonl"),
        ("qwen_e3", "qwen_e3_ai_human_comedy.jsonl"),
    ]
    data = {}
    for name, fn in datasets:
        p = QD / fn
        rows = load(p)
        data[name] = rows
        st = base_stats(rows, name)
        st["hygiene"] = hygiene(rows)
        st["names"] = name_stats(rows)
        report[name] = st

    # ---- V44 by tag ----
    report["v44_by_tag"] = {}
    v44 = data["v44_story_mix"]
    by_tag = collections.defaultdict(list)
    for r in v44:
        by_tag[r.get("tag", "")].append(r)
    for t, rs in by_tag.items():
        d = {"rows": len(rs), "answer_chars_p50": round(statistics.median([len(str(r.get("answer", ""))) for r in rs]))}
        ns = name_stats(rs)
        d["lao_zhou_rows"] = ns["known_rows"].get("老周", 0)
        d["lao_zhou_pct"] = pct(d["lao_zhou_rows"], len(rs))
        d["chenmo_rows"] = ns["known_rows"].get("陈默", 0)
        d["chenshen_rows"] = ns["known_rows"].get("陈深", 0)
        d["top_known"] = dict(sorted(ns["known_rows"].items(), key=lambda kv: -kv[1])[:6])
        d["hygiene"] = hygiene(rs)
        report["v44_by_tag"][t] = d

    # ---- Qwen e2 breakdown ----
    e2 = data["qwen_e2"]
    report["qwen_e2_by_tag"] = {}
    b2 = collections.defaultdict(list)
    for r in e2:
        b2[r.get("tag", "")].append(r)
    for t, rs in b2.items():
        ns = name_stats(rs)
        report["qwen_e2_by_tag"][t] = {
            "rows": len(rs),
            "lao_zhou_rows": ns["known_rows"].get("老周", 0),
            "chenshen_rows": ns["known_rows"].get("陈深", 0),
            "yue_rows": ns["known_rows"].get("夜神月", 0),
            "top_known": dict(sorted(ns["known_rows"].items(), key=lambda kv: -kv[1])[:8]),
            "prompt_templates": dict(collections.Counter(
                str(r.get("prompt", ""))[:12].split("\n")[0] for r in rs).most_common(8)),
        }
    # general_story source tags
    gen = b2.get("general_story", [])
    report["qwen_e2_general_sources"] = dict(collections.Counter(r.get("src_tag", "?") for r in gen).most_common())
    report["qwen_e2_general_lao_zhou"] = sum(1 for r in gen if "老周" in str(r.get("answer", "")))
    report["qwen_e2_general_chenshen"] = sum(1 for r in gen if "陈深" in str(r.get("answer", "")))
    report["qwen_e2_general_helmet"] = sum(1 for r in gen if "头盔" in str(r.get("answer", "")))
    report["qwen_e2_general_lab"] = sum(1 for r in gen if "实验室" in str(r.get("answer", "")))
    report["qwen_e2_general_top_lao"] = name_stats(gen)["lao_top"]

    # ---- Qwen e3 breakdown ----
    e3 = data["qwen_e3"]
    report["qwen_e3_by_tag"] = {}
    for t, rs in collections.defaultdict(list, {k: [r for r in e3 if r.get("tag") == k] for k in {r.get("tag") for r in e3}}).items():
        ns = name_stats(rs)
        report["qwen_e3_by_tag"][t] = {
            "rows": len(rs),
            "ai_human_kw_rows": sum(1 for r in rs if any(k in (str(r.get("prompt", "")) + str(r.get("answer", ""))) for k in ("变成人", "变人", "转世", "成精", "有了身体", "当人"))),
            "chenshen_rows": ns["known_rows"].get("陈深", 0),
            "top_known": dict(sorted(ns["known_rows"].items(), key=lambda kv: -kv[1])[:6]),
        }

    # ---- V44d name-dropout effect ----
    d44 = data["v44d_domain"]
    report["v44d_name_dropout"] = {
        "rows": len(d44),
        "name_dropout_true": sum(1 for r in d44 if r.get("name_dropout")),
        "lao_zhou_occ": sum(str(r.get("answer", "")).count("老周") for r in d44),
        "lao_zhou_rows": sum(1 for r in d44 if "老周" in str(r.get("answer", ""))),
        "chenmo_rows": sum(1 for r in d44 if "陈默" in str(r.get("answer", ""))),
        "chenshen_rows": sum(1 for r in d44 if "陈深" in str(r.get("answer", ""))),
        "top_lao": name_stats(d44)["lao_top"],
        "variants": dict(collections.Counter(str(r.get("variant")) for r in d44)),
    }

    # ---- most common opening phrases (answer first 10 chars) ----
    def openers(rows, n=12):
        c = collections.Counter()
        for r in rows:
            a = re.sub(r"\s+", "", str(r.get("answer", "")))
            if len(a) >= 8:
                c[a[:8]] += 1
        return dict(c.most_common(n), )

    report["openers"] = {k: openers(v) for k, v in data.items()}

    out = QD / "story_sft_audit.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- console report ----
    def show(title):
        print("\n=== " + title + " ===")

    show("dataset overview")
    for name, _ in datasets:
        s = report[name]
        print(f"{name:14s} rows={s['rows']:6d} uniq_pa={s['unique_prompt_answer']:6d} dup={s['duplicate_rows']:5d} "
              f"ans p50/p90/max={s['answer_chars_p50']}/{s['answer_chars_p90']}/{s['answer_chars_max']} "
              f"老周rows={s['names']['known_rows'].get('老周', 0)} 陈深rows={s['names']['known_rows'].get('陈深', 0)}")
        print("   tags:", dict(list(s["tags"].items())[:8]))
        print("   hygiene:", s["hygiene"])
        print("   老X top:", s["names"]["lao_top"])

    show("V44 by tag (complete story tags)")
    for t, d in report["v44_by_tag"].items():
        if t in FULL_TAGS:
            print(f"{t:18s} rows={d['rows']:5d} 老周={d['lao_zhou_rows']:5d} ({d['lao_zhou_pct']:4.1f}%) "
                  f"陈默={d['chenmo_rows']:4d} 陈深={d['chenshen_rows']:4d} ans_p50={d['answer_chars_p50']} "
                  f"hygiene={ {k:v for k,v in d['hygiene'].items() if k in ('prompt_qa_template','prompt_type_artifact','prompt_bad_title','prompt_meta_leak','answer_lt80','answer_no_end_punct','answer_letter_like')} }")

    show("Qwen e2 by tag")
    for t, d in report["qwen_e2_by_tag"].items():
        print(t, {k: v for k, v in d.items() if k != "prompt_templates"})
        print("  prompt templates:", d["prompt_templates"])
    print("general_story sources:", report["qwen_e2_general_sources"])
    print("general_story 老周 rows:", report["qwen_e2_general_lao_zhou"], "陈深:", report["qwen_e2_general_chenshen"],
          "头盔:", report["qwen_e2_general_helmet"], "实验室:", report["qwen_e2_general_lab"])
    print("general_story 老X top:", report["qwen_e2_general_top_lao"])

    show("Qwen e3 by tag")
    for t, d in report["qwen_e3_by_tag"].items():
        print(t, d)

    show("V44d name dropout")
    print(report["v44d_name_dropout"])

    show("top openers")
    for k, v in report["openers"].items():
        print(k, v)

    print("\nWROTE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
