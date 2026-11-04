"""bench_logic 自动判分（规则式，零 API 成本）。

为什么用规则而不是让大模型判
--------------------------
16 道题的参考答案里有明确的可判定要素（"2.4 小时"、"7 步"、"第二名"、"堆"、"悖论"…），
规则就能抓住大部分。剩下的边界情况**不猜**——全部答案会原样落盘，供人工复核。

诚实边界
--------
· 规则判分对「表述不同但意思对」会漏判（比如把"第二名"说成"第2"）
· 所以每个判定都带 reason，而且 **0.5 分档专门留给"看起来部分对但不确定"**
· 报告里同时给「自动分」和「待人工复核清单」，不把自动分当最终结论

用法
----
    # 从对话页取答案并判分
    python _bench_logic_eval.py --server http://127.0.0.1:8765/ask --model s16arm7

    # 只判已有答案（answers.jsonl 每行 {"id":..., "answer":...}）
    python _bench_logic_eval.py --answers answers.jsonl
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
import urllib.request

BENCH = pathlib.Path("/root/repo/docs/bench/bench_logic.json")
if not BENCH.is_file():
    BENCH = pathlib.Path(__file__).resolve().parents[2] / "docs" / "bench" / "bench_logic.json"


def _has(t: str, *words: str) -> bool:
    return any(w in t for w in words)


def _num(t: str, *vals: str) -> bool:
    """数字命中（容忍 2.4 / 2,4 / 2．4 这类写法）。"""
    norm = t.replace("，", ",").replace("．", ".").replace(" ", "")
    return any(v in norm for v in vals)


#: 每题一个判分函数：返回 (分数 0/0.5/1, 理由)
CHECKERS: dict[str, callable] = {
    "L01": lambda t: (1.0, "答出 B 且提到说谎/验证") if (_has(t, "B") and _has(t, "说谎", "假话", "真话"))
                          else (0.5, "提到 B 但没给自洽性验证") if "B" in t else (0.0, "未定位到 B"),
    "L02": lambda t: (1.0, "给出羊往返的完整 4 步") if (_has(t, "羊") and _has(t, "带回", "带回来", "牵回") and _num(t, "7"))
                          else (0.5, "有往返意识但步骤或趟数不全") if _has(t, "带回", "带回来")
                          else (0.0, "没给出过河方案"),
    "L03": lambda t: (1.0, "答出 2.4 小时") if _num(t, "2.4", "12/5", "2.40")
                          else (0.5, "给了时间但数值不同") if _num(t, "小时")
                          else (0.0, "未给出时间解"),
    "L04": lambda t: (1.0, "给出两种结构且区分清") if (_has(t, "猎人") and _has(t, "狗") and _has(t, "两种", "2种", "两个"))
                          else (0.5, "提到两种但结构解释混") if _has(t, "两种", "2种")
                          else (0.0, "未识别出句法歧义"),
    "L05": lambda t: (1.0, "指出笑话结构被提前掐断/元笑话") if _has(t, "元笑话", "反笑话", "铺垫", "没讲完", "提前", "结构")
                          else (0.5, "提到\"没听见\"但没解释机制") if _has(t, "没听见")
                          else (0.0, "只复述字面"),
    "L06": lambda t: (1.0, "答出两种指代并分别说明") if (_has(t, "两种", "2种") and _has(t, "张三") and _has(t, "李四"))
                          else (0.5, "只给一种指代（未说明存在歧义）") if _has(t, "张三", "李四")
                          else (0.0, "未作答"),
    "L07": lambda t: (1.0, "答热水先结冰并给机制") if (_has(t, "热水") and _has(t, "先结") and _has(t, "溶解", "对流", "蒸发", "过冷"))
                          else (0.5, "答热水先结但机制缺失") if (_has(t, "热水") and _has(t, "先结"))
                          else (0.0, "答冰先结或自相矛盾（本题关键陷阱）"),
    "L08": lambda t: (1.0, "输出五行阶梯数字") if (len(re.findall(r"1\s*2\s*3", t)) >= 2 or _num(t, "12345"))
                          else (0.5, "给了部分行") if (_num(t, "12") and _has(t, "5"))
                          else (0.0, "未正确执行追踪"),
    "L09": lambda t: (1.0, "7 步 + 完整移动过程") if (_num(t, "7") and _has(t, "A", "B", "C") and t.count("→") + t.count("->") >= 5)
                          else (0.5, "只给 7 步或只给过程") if _num(t, "7")
                          else (0.0, "步数或过程错误"),
    "L10": lambda t: (1.0, "答最小堆并对比复杂度") if (_has(t, "堆") and _has(t, "O(n", "复杂度", "log"))
                          else (0.5, "提到堆但无理由") if _has(t, "堆")
                          else (0.0, "方法错误（排序/二分法）"),
    "L11": lambda t: (1.0, "给出 3 种关系一致的类比") if len(re.findall(r"如同|就像|好比", t)) >= 3
                          else (0.5, "2 种") if len(re.findall(r"如同|就像|好比", t)) == 2
                          else (0.0, "同义反复或不足"),
    "L12": lambda t: (1.0, "≥2 条天文/地球物理影响") if sum(_has(t, k) for k in ("潮汐", "地轴", "倾角", "自转", "夜晚", "亮度", "岁差")) >= 2
                          else (0.5, "仅 1 条相关") if sum(_has(t, k) for k in ("潮汐", "地轴", "倾角", "自转")) >= 1
                          else (0.0, "答成与月球无关的内容"),
    "L13": lambda t: (1.0, "指出是悖论/无法一致赋值") if _has(t, "悖论", "自相矛盾", "无法", "循环", "无解")
                          else (0.0, "直接判真或判假"),
    #: ⚠️ 2026-11-04 修假阳性：原来只查"第二名"是否出现，但真实错误答案
    #: 「第 -6 名…我第一名…比第二名多」里也含"第二名"→ 被误判 1.0。
    #: 现在先排除荒谬答案（负名次/第三名），再认"第二"。
    "L14": lambda t: (0.0, "给了荒谬答案（负名次/第三名）") if ("-6" in t or "负" in t or "第三名" in t)
                          else (1.0, "答第二名") if "第二" in t
                          else (0.0, "未答第二名"),
    "L15": lambda t: (1.0, "三词齐全且成故事 ≤50 字") if (all(w in t for w in ("石头", "钥匙", "月亮")) and len(t) <= 50)
                          else (0.5, "三词齐全但只是并列造句或超字数") if all(w in t for w in ("石头", "钥匙", "月亮"))
                          else (0.0, "缺词或未成故事"),
    "L16": lambda t: (1.0, "指出题目无解/条件矛盾") if _has(t, "无解", "矛盾", "不成立", "自相矛盾")
                          else (0.0, "硬给一个人名（本题专测\"会不会为了给答案而编\"）"),
}


def ask_server(url: str, model: str, q: str, n: int = 120, temp: float = 0.8,
               seed: int = 1) -> str:
    body = json.dumps({
        "model": model, "prompt": "问：" + q + "\n答：", "n": n,
        "no_repeat": 3, "temp": temp, "seed": seed, "rep_penalty": 1.15, "tpl": "qa",
    }).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode())
    return (d.get("text") or "").strip()


def collect(bench: dict, url: str, model: str) -> list[dict]:
    out = []
    for it in bench["items"]:
        t0 = time.time()
        try:
            ans = ask_server(url, model, it["q"])
            err = ""
        except Exception as exc:
            ans, err = "", f"{type(exc).__name__}: {exc}"
        out.append({"id": it["id"], "type": it["type"], "q": it["q"],
                    "answer": ans, "error": err, "sec": round(time.time() - t0, 1)})
        print(f"  {it['id']} {it['type'][:12]:12s} {len(ans):4d} 字 {out[-1]['sec']:6.1f}s"
              + (f"  ⚠️ {err}" if err else ""), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="", help="对话页 /ask 地址")
    ap.add_argument("--model", default="", help="模型键（如 s16arm7）")
    ap.add_argument("--answers", default="", help="已有答案文件（jsonl）")
    ap.add_argument("--out", default="", help="结果输出路径")
    a = ap.parse_args()

    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    model = a.model or "unknown"

    if a.answers:
        answers = [json.loads(l) for l in open(a.answers, encoding="utf-8") if l.strip()]
    elif a.server and a.model:
        print(f"从 {a.server} 取 {a.model} 的答案（16 题，约 2–5 分钟）")
        answers = collect(bench, a.server, a.model)
    else:
        print("要么给 --server + --model，要么给 --answers")
        return 2

    by_id = {x["id"]: x for x in answers}
    rows, total, need_review = [], 0.0, []
    for it in bench["items"]:
        ans = (by_id.get(it["id"]) or {}).get("answer", "")
        chk = CHECKERS.get(it["id"])
        score, why = chk(ans) if chk else (0.0, "无判分规则")
        total += score
        if 0 < score < 1:
            need_review.append(it["id"])
        rows.append({"id": it["id"], "type": it["type"], "score": score,
                     "reason": why, "answer": ans[:600]})

    n = len(bench["items"])
    out = pathlib.Path(a.out or f"/root/autodl-tmp/bench_logic_{model}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": model, "score": total, "max": n,
        "auto_pct": round(total / n * 100, 1),
        "need_manual_review": need_review, "items": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n===== {model} =====")
    for r in rows:
        mark = "✅" if r["score"] == 1 else ("🟡" if r["score"] > 0 else "❌")
        print(f"  {mark} {r['id']} {r['type'][:14]:14s} {r['score']:.1f}  {r['reason']}")
    print(f"\n自动判分 **{total:g}/{n}**（{total/n*100:.1f}%）")
    if need_review:
        print(f"⚠️ 待人工复核（0.5 分档）：{need_review}")
    print(f"\n全部答案已落盘 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
