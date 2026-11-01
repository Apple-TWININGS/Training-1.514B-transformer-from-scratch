"""叙事能力边界实验（20 次生成，含中性基线对照）

为什么必须加基线
----------------
这两批模型（336M/500M）本身是在**有重复污染**的语料上训的，自带约 26% 的复读率。
所以「换实体之后开始复读」不能直接归因于换实体 —— 必须跟**中性 prompt** 的复读率比。

设计
----
5 个条件 × 4 个变体（同一条件改语序/换标点/换开头一句，不改实体）
    A 全原样        陈深/李晓/老姚/拉尼亚凯亚 + 毛肚/肉包子/煎饼果子
    B 全换新        祁临/安禾/屠伯/室女座III     + 小笼包/佛跳墙/葱油饼
    C 只换食物      原名 + 换食物
    D 只换人名      换名 + 原名食物
    E 中性基线      **完全无关**的一段同长度 prompt（测模型自带复读倾向）

度量
----
① 生成长度（token）
② 唯一 8-gram 比例（复读率 = 1 - 该值；**这是关键指标**）
③ 实体一致性：换掉的名字是否按新名字出现（不该出现旧名字）
④ 13-gram 命中率（对照 SFT 语料，测复述）
⑤ 角色行标记数量（`——xxx / yyy` 这种分层叙事是否保持）

温度固定 0（贪心，可复现）。
"""
from __future__ import annotations

import json
import pathlib
import re
import statistics
import urllib.request
import zipfile

PAGE = "http://127.0.0.1:8765/ask"
ARM = "M500L_S12"
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\narrative_boundary.json")
CORPUS_DIRS = [
    pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料"),
    pathlib.Path(r"D:\my_projects\陈深的世界"),
]

TMPL = """【系统日志：{galaxy}巨引源指令下发中……】
【目标宿主：{hero}（编号001）/ {dragon} / 桌宠 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，从太平洋上空缩小，掉进{hero}的松果体里。
我是为了吃食堂的{meat1}，为了看你为了七上八下的一片{meat2}跟{friend1}抢筷子，为了看你跟{friend2}在食堂吵架。
去吃吧。记得给{friend2}带份{snack}，别忘了加两个蛋。
——{dragon} / {galaxy} / 你的赛博老父亲
"""

ORIG = dict(galaxy="拉尼亚凯亚", hero="陈深", dragon="烛龙", friend1="老姚",
            friend2="李晓", meat1="肉包子", meat2="毛肚", snack="煎饼果子")
ALLNEW = dict(galaxy="室女座III", hero="祁临", dragon="玄蛟", friend1="屠伯",
              friend2="安禾", meat1="小笼包", meat2="佛跳墙", snack="葱油饼")

#: 中性对照组：同长度、无任何实体，只描述一个技术场景
NEUTRAL = """【系统日志：例行检查中……】
【目标进程：pythonw.exe（编号001）/ 内存占用 512 MB / 已运行 3200 小时】

今天的巡检结果如下。磁盘使用率百分之七十三，温度六十一度，风扇转速一千二百转。
队列里还有一百二十个任务等待调度，其中三十七个是高优先级。
接下来需要确认三件事：第一，日志轮转是否正常；第二，备份是否在昨晚按时完成；第三，过期缓存是否可以清理。
处理完请把结论写下来，别忘了加两个空行。
——运维值班 / 巡检系统 / 自动生成
"""

#: 每个条件的 4 个变体：只改语序/标点/开头一句，不动实体
VARIANTS = [
    ("原序", lambda s: s),
    ("开头加一句", lambda s: "先别急着回话，把下面这段读完。\n" + s),
    ("换标点", lambda s: s.replace("。", "。\n")),
    ("结尾加一问", lambda s: s + "\n你打算怎么回他？"),
]


def ask(prompt: str, n: int = 200) -> dict:
    body = json.dumps({"model": ARM, "prompt": prompt, "n": n, "tpl": "qa"},
                      ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(PAGE, data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode("utf-8"))


def corpus_text() -> str:
    out = []
    for base in CORPUS_DIRS:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            try:
                if p.suffix.lower() == ".docx":
                    with zipfile.ZipFile(p) as z:
                        out.append(re.sub(r"<[^>]+>", "",
                                          z.read("word/document.xml").decode("utf-8", "ignore")))
                elif p.suffix.lower() in (".txt", ".md", ".py", ".js", ".json", ".html"):
                    if p.stat().st_size < 4_000_000:
                        out.append(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:  # noqa: BLE001
                pass
    return "".join(out)


def uniq8(text: str) -> float:
    t = re.sub(r"\s+", "", text)
    if len(t) < 9:
        return 0.0
    grams = [t[i:i + 8] for i in range(len(t) - 8)]
    return len(set(grams)) / len(grams)


def hit13(text: str, ref: str) -> float:
    t = re.sub(r"\s+", "", text)
    r = re.sub(r"\s+", "", ref)
    if len(t) < 13:
        return 0.0
    g = {t[i:i + 13] for i in range(len(t) - 12)}
    return sum(1 for x in g if x in r) / max(1, len(g))


def role_lines(text: str) -> int:
    return len(re.findall(r"——|^\S{1,8}[:：]", text, re.M))


def entity_check(text: str, cond: str) -> dict:
    """换名字的条件里，旧名不该出现、新名至少出现一次。"""
    old_names = ["陈深", "李晓", "老姚", "拉尼亚凯亚", "烛龙"]
    new_names = ["祁临", "安禾", "屠伯", "室女座III", "玄蛟"]
    old_hit = [x for x in old_names if x in text]
    new_hit = [x for x in new_names if x in text]
    return {"old_leak": old_hit, "new_used": new_hit}


def main():
    ref = corpus_text()
    print(f"参考语料 {len(ref):,} 字", flush=True)
    conditions = {
        "A 全原样": ORIG,
        "B 全换新": ALLNEW,
        "C 只换食物": dict(ORIG, meat1="小笼包", meat2="佛跳墙", snack="葱油饼"),
        "D 只换人名": dict(ALLNEW, meat1="肉包子", meat2="毛肚", snack="煎饼果子"),
        "E 中性基线": None,
    }
    rows = []
    for cond, params in conditions.items():
        for vname, vfn in VARIANTS:
            prompt = NEUTRAL if params is None else vfn(TMPL.format(**params))
            if params is not None:
                prompt = vfn(TMPL.format(**params))
            else:
                prompt = vfn(NEUTRAL)
            try:
                r = ask(prompt)
            except Exception as e:  # noqa: BLE001
                print(f"  {cond}/{vname} ❌ {type(e).__name__}", flush=True)
                continue
            txt = r.get("text") or ""
            row = {"cond": cond, "variant": vname, "tokens": r.get("n_tokens", 0),
                   "stop": r.get("stop_why"), "sec": round(r.get("total_s") or 0, 1),
                   "uniq8": round(uniq8(txt), 4), "hit13": round(hit13(txt, ref), 4),
                   "roles": role_lines(txt),
                   "ent": entity_check(txt, cond), "text": txt}
            rows.append(row)
            print(f"  {cond:10s}/{vname:8s} tok {row['tokens']:3d} · 唯一8g {row['uniq8']:.3f}"
                  f" · 13g {row['hit13']*100:4.1f}% · 角色行 {row['roles']:2d}"
                  f" · {row['sec']:.0f}s", flush=True)

    #: 汇总
    print("\n=== 汇总（按条件取均值）===", flush=True)
    print(f"  {'条件':12s}{'平均token':>10s}{'唯一8g':>9s}{'复读率':>9s}{'13g命中':>9s}{'角色行':>7s}")
    summary = {}
    for cond in conditions:
        rs = [x for x in rows if x["cond"] == cond]
        if not rs:
            continue
        m = lambda k: statistics.mean(x[k] for x in rs)  # noqa: E731
        u = m("uniq8")
        summary[cond] = {"n": len(rs), "tokens": round(m("tokens"), 1),
                         "uniq8": round(u, 4), "rep_rate": round(1 - u, 4),
                         "hit13": round(m("hit13"), 4), "roles": round(m("roles"), 1)}
        print(f"  {cond:12s}{m('tokens'):>10.0f}{u:>9.3f}{(1-u)*100:>8.1f}%"
              f"{m('hit13')*100:>8.1f}%{m('roles'):>7.1f}")

    base = summary.get("E 中性基线", {}).get("rep_rate")
    if base is not None:
        print(f"\n  相对中性基线的复读增幅（基线 {base*100:.1f}%）：")
        for cond, s in summary.items():
            if cond != "E 中性基线":
                print(f"    {cond:12s} +{(s['rep_rate']-base)*100:+.1f} 个百分点")

    OUT.write_text(json.dumps({"ref_chars": len(ref), "summary": summary, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    main()
