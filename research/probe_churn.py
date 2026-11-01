"""换手量：两档模型在**同一批题**上「净差」与「实际翻转条数」的分解。

为什么必须单列这件事：`acc` 是逐条命中的**有损摘要**。两档可以净差 0（一进一出抵消），
而实际换了 32 条题 —— 只报 Δacc 会把「决策边界大幅移动、方向互相抵消」读成
「两档一样」。这不是「指标是错的」（那是另一类问题，解法是换指标），
而是「指标是对的但它不完整」，解法是**同时报换手量**。

每一对给出：`掉`（A 对 → B 错）/ `得`（A 错 → B 对）/ 换手 = 掉 + 得 /
净差 = 得 − 掉，以及 McNemar 的两格 b、c、卡方近似 p 与**精确二项 p**。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

# ⚠️ 这里早先写的是 `os.environ.get("TRAIN_REPO", r"D:\my_projects\...")` —— 一个
# **Windows 绝对路径**，而且取不到就 SystemExit。后果不是「退到默认」而是
# **整条链在 A800 上直接退出**：逐条预测向量要 import 本模块的 `pair_stats`，
# 于是那一步在训练机上一行都跑不出来。项目里其它模块一律用 `HERE.parent`，
# 本文件是唯一的例外。改成同一写法，两机都成立，判据一个数没动。
HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.posttrain_mc import mcnemar_p  # noqa: E402

#: 「净差≈0 但换手大」的判据，预先定死，不按结果调：
#: 净差 ≤ 2 条（< 1% 的题，肉眼读作「一样」）而换手 ≥ 10% 的题。
NET_SMALL = 2
FLIP_FRAC = 0.10


def exact_mcnemar_p(b: int, c: int) -> float:
    """精确二项（双侧）McNemar：不一致的 b+c 条里，按 0.5 分到哪一边。

    ⚠️ 卡方近似在 b+c 很小的时候很粗 —— 实测有一对是 b=8 / c=15，
    卡方近似给 0.06 量级。这里两个都给，别只信一个。
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def pair_stats(a: list[int], b: list[int], ra: list[int] | None = None,
               rb: list[int] | None = None) -> dict:
    """两档在同一批题上的四格分解 + 两个 p 值 + 名次换手。"""
    lose = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    gain = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = len(a)
    out = {"n": n, "hits_a": sum(a), "hits_b": sum(b),
           "net_items": gain - lose, "net_acc": round((gain - lose) / n, 4),
           "flips": gain + lose, "flip_rate": round((gain + lose) / n, 4),
           "lose_a_right_b_wrong": lose, "gain_a_wrong_b_right": gain,
           "same_right": sum(1 for x, y in zip(a, b) if x == 1 and y == 1),
           "same_wrong": sum(1 for x, y in zip(a, b) if x == 0 and y == 0),
           "mcnemar_b": lose, "mcnemar_c": gain,
           "p_chi2_approx": mcnemar_p(a, b),
           "p_exact_binom": round(exact_mcnemar_p(lose, gain), 6)}
    if ra and rb:
        d = [abs(x - y) for x, y in zip(ra, rb)]
        out |= {"rank_mean_abs_delta": round(sum(d) / n, 4),
                "rank_changed": sum(1 for v in d if v != 0),
                "rank_changed_rate": round(sum(1 for v in d if v != 0) / n, 4)}
    return out


def analyse(ev: dict, *, name: str, path: str = "") -> dict:
    """一个评测 JSON → 每个子集上两两配对的换手表。

    逐条命中/名次向量**一并存进产物**：这样 §换手量那一节的每个数字都能只靠这一份
    文件复算，不必回头依赖别人那份评测 JSON（那份没进白名单、随时可能被重跑覆盖）。
    """
    stages = list(ev["stages"])
    res = {"name": name, "n_items": ev["n_items"], "stages": stages,
           "finished": ev.get("finished"), "amp": ev.get("amp"),
           "source_path": path, "checkpoints": ev.get("checkpoints"),
           "hits_by_stage": {s: list(ev["stages"][s]["hits"]) for s in stages},
           "ranks_by_stage": {s: list(ev["stages"][s]["ranks"]) for s in stages},
           "subsets": {}}
    for sub in ("all", "cloze", "code"):
        rows = []
        for i, x in enumerate(stages):
            for y in stages[i + 1:]:
                sx, sy = ev["stages"][x]["subsets"][sub], ev["stages"][y]["subsets"][sub]
                st = pair_stats(sx["hits"], sy["hits"], sx.get("ranks"), sy.get("ranks"))
                st |= {"a": x, "b": y,
                       "flagged": (abs(st["net_items"]) <= NET_SMALL
                                   and st["flip_rate"] >= FLIP_FRAC)}
                rows.append(st)
        rows.sort(key=lambda r: -r["flips"])
        res["subsets"][sub] = {"n": rows[0]["n"], "pairs": rows,
                               "flagged": [f"{r['a']}-{r['b']}" for r in rows if r["flagged"]]}
    return res


def cross_file_jitter(a: dict, b: dict, sa: str, sb: str, label: str) -> dict:
    """**同一组权重**在两次评测里的差异 —— 这是这把尺子的测量噪声底。

    ⚠️ 两份 JSON 的 `amp` 不同（off vs bf16），而 `score_mc_items` 是确定性的：
    差异只能来自 autocast 改变了 logits 尾数、把小分差的名次翻掉。这条噪声底
    必须报出来，否则「Δacc 只有 0.02」这种结论没有参照。
    """
    rows = {}
    for sub in ("all", "cloze", "code"):
        ha = a["stages"][sa]["subsets"][sub]["hits"]
        hb = b["stages"][sb]["subsets"][sub]["hits"]
        rows[sub] = pair_stats(ha, hb, a["stages"][sa]["subsets"][sub].get("ranks"),
                               b["stages"][sb]["subsets"][sub].get("ranks"))
    return {"label": label, "subsets": rows}


def _md_table(res: dict, sub: str) -> list[str]:
    rows = res["subsets"][sub]["pairs"]
    L = [f"**{sub}（n={res['subsets'][sub]['n']}）**", "",
         "| 配对（A → B） | 掉（A对B错） | 得（A错B对） | 换手 | 换手率 | 净差(条) | "
         "Δacc | 同对→同对 | 同错→同错 | 名次均变 | 名次变了的条数 | "
         "McNemar b | McNemar c | 卡方近似 p | 精确二项 p |", 
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        star = " ⚠️" if r["flagged"] else ""
        L.append(f"| {r['a']} → {r['b']}{star} | {r['lose_a_right_b_wrong']} | "
                 f"{r['gain_a_wrong_b_right']} | **{r['flips']}** | {r['flip_rate']:.3f} | "
                 f"{r['net_items']:+d} | {r['net_acc']:+.4f} | {r['same_right']} | "
                 f"{r['same_wrong']} | {r['rank_mean_abs_delta']:.3f} | "
                 f"{r['rank_changed']} | {r['mcnemar_b']} | {r['mcnemar_c']} | "
                 f"{r['p_chi2_approx']:.4f} | {r['p_exact_binom']:.5f} |")
    L.append("")
    if res["subsets"][sub]["flagged"]:
        L.append(f"⚠️ 净差 ≤ {NET_SMALL} 条、换手 ≥ {FLIP_FRAC:.0%} 的配对："
                 + "、".join(f"`{k}`" for k in res["subsets"][sub]["flagged"]))
    else:
        L.append(f"（没有「净差 ≤ {NET_SMALL} 条且换手 ≥ {FLIP_FRAC:.0%}」的配对）")
    L.append("")
    return L


def render(all_res: list[dict], jitter: list[dict]) -> str:
    L: list[str] = []
    for res in all_res:
        L += [f"### {res['name']}", "",
              f"（评测文件 `finished={res['finished']}`，amp={res['amp']}，"
              f"题量 {res['n_items']}）", ""]
        for sub in ("all", "cloze", "code"):
            L += _md_table(res, sub)
    if jitter:
        L += ["### 尺子的噪声底：同一组权重、两次评测", "",
              "两份评测 JSON 的 `amp` 不同（fp32 vs bf16），权重与题完全相同。"
              "`score_mc_items` 无随机性，所以差异只能来自 autocast 改了 logits 尾数、"
              "把小分差的名次翻掉。", "",
              "| 同一组权重 | 子集 | 换手 | 换手率 | 净差(条) | 名次均变 | 卡方近似 p |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for j in jitter:
            for sub, r in j["subsets"].items():
                L.append(f"| {j['label']} | {sub} | **{r['flips']}** | {r['flip_rate']:.3f} | "
                         f"{r['net_items']:+d} | {r['rank_mean_abs_delta']:.3f} | "
                         f"{r['p_chi2_approx']:.4f} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="净差 vs 换手量（逐条命中向量的四格分解）")
    p.add_argument("--eval", action="append", required=True, help="名字=路径")
    p.add_argument("--jitter", action="append", default=[],
                   help="同一组权重的两次评测：`跑A名:stage|跑B名:stage`")
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default=None)
    a = p.parse_args()
    evs = {}
    all_res = []
    for spec in a.eval:
        name, _, path = spec.partition("=")
        evs[name] = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        all_res.append(analyse(evs[name], name=name, path=path))
    jitter = []
    for spec in a.jitter:
        left, _, right = spec.partition("|")
        na, _, sta = left.partition(":")
        nb, _, stb = right.partition(":")
        jitter.append(cross_file_jitter(evs[na], evs[nb], sta, stb,
                                        f"{na}:{sta} vs {nb}:{stb}"))
    md = render(all_res, jitter)
    pathlib.Path(a.out_json).write_text(
        json.dumps({"runs": all_res, "jitter": jitter}, ensure_ascii=False, indent=1),
        encoding="utf-8", newline="\n")
    if a.out_md:
        pathlib.Path(a.out_md).write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
