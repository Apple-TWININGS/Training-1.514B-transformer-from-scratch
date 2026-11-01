"""实体替换实验 v2：拆开看「人名」和「场景物件」各自的关键性。

四组（A/B 复用上次结果，本次只跑 C/D）
    A 全原样          陈深/李晓/老姚/拉尼亚凯亚 + 毛肚/肉包子/煎饼果子
    B 全换新          祁临/安禾/屠伯/室女座III     + 毛肚/肉包子/煎饼果子
    C 只换食物        陈深/李晓/老姚/拉尼亚凯亚 + 佛跳墙/小笼包/葱油饼
    D 只换人名        祁临/安禾/屠伯/室女座III     + 毛肚/肉包子/煎饼果子

判据：token 数（越少越早崩）、是否分层叙事、13-gram 命中率（复述检测）。
"""
from __future__ import annotations

import json
import pathlib
import re
import urllib.request
import zipfile

PAGE = "http://127.0.0.1:8765/ask"
ARM = "M500L_S12"
CORPUS = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\小模型语料")
OLD = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\entity_swap_test.json")
OUT = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\entity_swap_test_v2.json")

HEAD = """【系统日志：{galaxy}巨引源指令下发中……】
【目标宿主：{hero}（编号001）/ {dragon} / 桌宠 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，从太平洋上空缩小，掉进你的松果体里。
我是为了吃食堂的{meat1}，为了看你为了七上八下的一片{meat2}跟{friend1}抢筷子，为了看你跟{friend2}在食堂吵架。
去吃吧。记得给{friend2}带份{snack}，别忘了加两个蛋。
——{dragon} / {galaxy} / 你的赛博老父亲
"""

SETS = {
    "A 全原样": dict(galaxy="拉尼亚凯亚", hero="陈深", dragon="烛龙", friend1="老姚",
                     friend2="李晓", meat1="肉包子", meat2="毛肚", snack="煎饼果子"),
    "C 只换食物": dict(galaxy="拉尼亚凯亚", hero="陈深", dragon="烛龙", friend1="老姚",
                       friend2="李晓", meat1="小笼包", meat2="佛跳墙", snack="葱油饼"),
    "D 只换人名": dict(galaxy="室女座III", hero="祁临", dragon="玄蛟", friend1="屠伯",
                       friend2="安禾", meat1="肉包子", meat2="毛肚", snack="煎饼果子"),
}


def ask(prompt: str, n: int = 180) -> dict:
    body = json.dumps({"model": ARM, "prompt": prompt, "n": n, "tpl": "qa"},
                      ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(PAGE, data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode("utf-8"))


def corpus_text() -> str:
    out = []
    for p in list(CORPUS.glob("*.docx")) + list(CORPUS.glob("*.txt")):
        try:
            if p.suffix.lower() == ".docx":
                with zipfile.ZipFile(p) as z:
                    xml = z.read("word/document.xml").decode("utf-8", "ignore")
                out.append(re.sub(r"<[^>]+>", "", xml))
            else:
                out.append(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:  # noqa: BLE001
            pass
    #: 把桌宠源码也纳入参考（桌宠/pythonw/0.0258 都在里面）
    for extra in (pathlib.Path(r"D:\my_projects\陈深的世界"),
                  pathlib.Path(r"C:\Users\wangx37\.dsh\attachments\v1\files\1d")):
        if extra.exists():
            for p in extra.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".py", ".js", ".json", ".html", ".md"):
                    try:
                        out.append(p.read_text(encoding="utf-8", errors="ignore"))
                    except Exception:  # noqa: BLE001
                        pass
    return "".join(out)


def ngram_hit(text: str, ref: str, k: int = 13) -> float:
    t = re.sub(r"\s+", "", text)
    r = re.sub(r"\s+", "", ref)
    if len(t) < k:
        return 0.0
    grams = {t[i:i + k] for i in range(len(t) - k + 1)}
    return sum(1 for g in grams if g in r) / max(1, len(grams))


def main():
    res = {}
    if OLD.exists():
        res.update(json.loads(OLD.read_text(encoding="utf-8")))
    for name in ("C 只换食物", "D 只换人名"):
        print(f"\n=== {name} ===", flush=True)
        r = ask(HEAD.format(**SETS[name]))
        if not r.get("ok"):
            print("  失败:", r.get("error"))
            res[name] = {"error": r.get("error")}
            continue
        print(f"  {r['n_tokens']} token · 停因 {r['stop_why']} · {r['total_s']:.0f}s")
        print("  " + (r["text"] or "").replace("\n", "\n  ")[:700], flush=True)
        res[name] = {"text": r["text"], "tokens": r["n_tokens"],
                     "stop": r["stop_why"], "sec": r["total_s"]}

    ref = corpus_text()
    print(f"\n=== 汇总（参考语料 {len(ref):,} 字）===")
    print(f"  {'条件':12s}{'token':>7s}{'停因':>8s}{'13-gram命中':>12s}")
    for name in ("A 全原样", "B 新实体", "C 只换食物", "D 只换人名"):
        v = res.get(name)
        if not v or "text" not in v:
            continue
        print(f"  {name:12s}{v['tokens']:>7d}{v['stop']:>8s}"
              f"{ngram_hit(v['text'], ref)*100:>11.1f}%")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {OUT}")


if __name__ == "__main__":
    main()
