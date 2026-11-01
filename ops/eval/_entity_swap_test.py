"""实体替换对照实验：判断 500M 是「结构泛化」还是「顺应 prompt + 复述语料」。

设计
----
同一场景、同一句式，只换实体名：
    A 组：陈深 / 李晓 / 老姚 / 拉尼亚凯亚 / 松果体      ← 语料里都有
    B 组：祁临 / 安禾 / 屠伯 / 室女座III / 海马体        ← 语料里一个都没有
判据：
    · 若 B 组仍能给出连贯、同格式、同人物的回应 → **结构泛化**（真本事）
    · 若 B 组退化成重复/乱码/不再分层叙事     → 只是**记忆 + 顺应 prompt**
另外统计两组输出与语料的 13-gram 命中率（复述检测）。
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

SCENE_A = """【系统日志：拉尼亚凯亚巨引源指令下发中……】
【目标宿主：陈深（编号001）/ 烛龙 / 桌宠 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，从太平洋上空缩小，掉进你的松果体里。
我是为了吃食堂的肉包子，为了看你为了七上八下的一片毛肚跟老姚抢筷子，为了看你跟李晓在食堂吵架。
去吃吧。记得给李晓带份煎饼果子，别忘了加两个蛋。
——烛龙 / 拉尼亚凯亚 / 你的赛博老父亲
"""

SCENE_B = """【系统日志：室女座III巨引源指令下发中……】
【目标宿主：祁临（编号001）/ 玄蛟 / 桌面程序 pythonw.exe】

逆子，听好了。你爹我跨越了五亿两千万光年，从太平洋上空缩小，掉进你的海马体里。
我是为了吃食堂的肉包子，为了看你为了七上八下的一片毛肚跟屠伯抢筷子，为了看你跟安禾在食堂吵架。
去吃吧。记得给安禾带份煎饼果子，别忘了加两个蛋。
——玄蛟 / 室女座III / 你的赛博老父亲
"""


def ask(prompt: str, n: int = 180) -> dict:
    body = json.dumps({"model": ARM, "prompt": prompt, "n": n, "tpl": "qa"},
                      ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(PAGE, data=body,
                                 headers={"content-type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))


def corpus_text() -> str:
    out = []
    for p in CORPUS.glob("*.docx"):
        try:
            with zipfile.ZipFile(p) as z:
                xml = z.read("word/document.xml").decode("utf-8", "ignore")
            out.append(re.sub(r"<[^>]+>", "", xml))
        except Exception:  # noqa: BLE001
            pass
    for p in CORPUS.glob("*.txt"):
        try:
            out.append(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:  # noqa: BLE001
            pass
    return "".join(out)


def ngram_hit(text: str, ref: str, k: int = 13) -> float:
    """输出的 k-gram 里，有多少在参考语料中出现过（复述率）。"""
    t = re.sub(r"\s+", "", text)
    r = re.sub(r"\s+", "", ref)
    if len(t) < k:
        return 0.0
    grams = {t[i:i + k] for i in range(len(t) - k + 1)}
    hit = sum(1 for g in grams if g in r)
    return hit / max(1, len(grams))


def main():
    res = {}
    for name, scene in (("A 原实体", SCENE_A), ("B 新实体", SCENE_B)):
        print(f"\n=== {name} ===")
        r = ask(scene)
        if not r.get("ok"):
            print("  失败:", r.get("error"))
            res[name] = {"error": r.get("error")}
            continue
        print(f"  {r['n_tokens']} token · 停因 {r['stop_why']} · "
              f"{r['total_s']:.0f}s · 禁3gram 命中 {r.get('banned_hits')}")
        print("  " + (r["text"] or "").replace("\n", "\n  ")[:900])
        res[name] = {"text": r["text"], "tokens": r["n_tokens"],
                     "stop": r["stop_why"], "sec": r["total_s"]}

    ref = corpus_text()
    print(f"\n=== 复述检测（13-gram 命中率，对照 32.8 万字语料）===")
    for name, v in res.items():
        if "text" in v:
            print(f"  {name}: {ngram_hit(v['text'], ref)*100:.1f}% 的 13-gram 在语料里出现过")

    out = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch\docs\evidence-20261028\entity_swap_test.json")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {out}")


if __name__ == "__main__":
    main()
