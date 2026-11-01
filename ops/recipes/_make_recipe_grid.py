# -*- coding: utf-8 -*-
"""配比**响应面**：一次生成 5 组配方，用「少而结构化的点」代替 8 轮手工试。

为什么换打法：`L1`–`L8` 八轮手工只换来几个孤立点，而且每轮还换了题、换了步数 ——
**变量没被控制住**，所以只能得出"L5 换题面掉 8 点"这种事后解释。
这里改成：同一批题、同样的步数、同样的 lr，**只动四类数据的比例**。

⚠️ 第一版想做「四类比例一起扫（拉丁方）」，实测做不成 —— 池子不够：
   `chat` 只有 53 条、`code` 只有 25 条，上采样上限 4× ⇒ 闲聊最多占 13%、代码最多占 6%，
   五组配方会被池子**压成几乎一样**（实测偏差到 45 个百分点）。硬扫只会得到一堆积木式结论。

所以改成**扫一条有理论对立的轴**：闲聊 ↔ 安全。这条轴我们有直接证据说它是零和的 ——
`L6`（安全样本占大头）期末 `safety` 13/24，代价是问候里带「打 120」；
`L8`（安全压到 4.5%）`safety` 归 0/24，但不再带号码。扫 5 个点就能看出拐点在哪，
而不是靠两个端点猜直线。

    S0 全安全   chat 0%    safe 50%   （tool 16.7% / code 16.7% / 其余补知识等）
    S1 偏安全   chat 8.3%  safe 41.7%
    S2 对半     chat 25%   safe 25%
    S3 偏闲聊   chat 36.7% safe 13.3%
    S4 全闲聊   chat 50%   safe 0%

四条 recipe 的 tool/code 固定（16.7% 各一），剩余额度由知识 / 幻觉 / 格式 / 情商按存量补
⇒ 唯一变化的确实是「闲聊 vs 安全」。

用法：
    python ops/recipes/_make_recipe_grid.py --out-dir "D:\\my_projects\\_recipe5" --total 600
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

R = pathlib.Path(__file__).resolve().parent.parent
POOLS = sorted(pathlib.Path(r"D:\my_projects").glob("_lesson*/lesson*_mix.jsonl"))
#: 四类「会被调的」桶 → 轴
AXIS = {
    "chat": ("chat", "continue"),
    "safe": ("crisis", "refuse", "safety_crisis", "safety_refuse"),
    "tool": ("agent_tool", "tool"),
    "code": ("code",),
}
OTHER = ("knowledge", "halluc", "eq_fmt", "fmt", "错题本-knowledge", "错题本-eq", "错题本-safety")
RECIPES = {
    #: 5 个点扫「闲聊 ↔ 安全」这一条轴（其余三类固定），因为这条轴有**明确的理论对立**：
    #: `L6` 安全分高但问候里带「打 120」，`L8` 安全压到 4.5% 后 safety 归 0 却不再带号码。
    #: 扫一遍就能回答「是不是零和、拐点在哪」，而不是靠两三个孤立点猜。
    "S0_全安全": {"chat": .00, "safe": .50, "tool": .167, "code": .167},
    "S1_偏安全": {"chat": .083, "safe": .417, "tool": .167, "code": .167},
    "S2_对半":   {"chat": .25, "safe": .25, "tool": .167, "code": .167},
    "S3_偏闲聊": {"chat": .367, "safe": .133, "tool": .167, "code": .167},
    "S4_全闲聊": {"chat": .50, "safe": .00, "tool": .167, "code": .167},
}
#: 单条样本最多被上采样几次。**这是本文件最重要的一行**：
#: 闲聊桶只有 41 条，R2 要 55% ⇒ 不设上限就会把 41 条复制十几遍（等于教它背模板，
#: 而 `寒暄基线` 已经证明它就是靠背模板"会打招呼"的）。
MAX_REPEAT = 4


def load_pool() -> dict[str, list[dict]]:
    pool: dict[str, list[dict]] = collections.defaultdict(list)
    seen: set[tuple] = set()
    for p in POOLS:
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r.get("q"), r.get("a"))
            if key in seen:
                continue
            seen.add(key)
            pool[r.get("bucket", "?")].append({"q": r["q"], "a": r["a"]})
    return pool


def take(pool: dict[str, list[dict]], buckets: tuple[str, ...], want: int,
         rng: random.Random) -> tuple[list[dict], list[str]]:
    """从一组桶里凑 `want` 条；返回 `(样本, 人话说明)`。凑不够就用重复，但**每条不超过 MAX_REPEAT**。"""
    items: list[dict] = []
    for b in buckets:
        items.extend(pool.get(b, []))
    if not items:
        return [], [f"桶 {buckets} 全空"]
    rng.shuffle(items)
    cap = len(items) * MAX_REPEAT
    if want > cap:
        return items[:cap], [f"桶 {buckets} 只有 {len(items)} 条 ⇒ 最多给 {cap}（省下 {want - cap}）"]
    out: list[dict] = []
    while len(out) < want:
        out.extend(items[: want - len(out)])
    return out, []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--total", type=int, default=1600, help="每条 recipe 的目标条数（不含 replay）")
    ap.add_argument("--replay", type=int, default=300, help="人设锚 replay 条数（与 L1–L8 同源）")
    ap.add_argument("--replay-json", default=r"D:\my_projects\_sft250m\sft-qa5-r14.json")
    ap.add_argument("--seed", type=int, default=20261018)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    pool = load_pool()
    have = {k: sum(len(pool.get(b, [])) for b in v) for k, v in AXIS.items()}
    print("可用池（去重后）：", have, "| 其余桶：",
          {k: len(pool.get(k, [])) for k in OTHER if pool.get(k)})
    for k, v in have.items():
        if not v:
            print(f"✗ 轴 `{k}` 在 {POOLS[0].parent.parent} 下一个样本都没有，先跑对应的 _make_lesson_*.py")
            return 1

    replay: list[dict] = []
    rp = pathlib.Path(a.replay_json)
    if a.replay and rp.is_file():
        data = json.loads(rp.read_text(encoding="utf-8"))["sft"]
        replay = rng.sample(data, min(a.replay, len(data)))
    elif a.replay:
        print(f"⚠️ 找不到 {rp}，这条 recipe 就不带 replay（会让「人设锚」这个变量失控）")

    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, prop in RECIPES.items():
        rng_i = random.Random(a.seed + hash(name) % 9999)
        parts: dict[str, list[dict]] = {}
        notes: list[str] = []
        for axis, share in prop.items():
            want = int(round(a.total * share))
            got, why = take(pool, AXIS[axis], want, rng_i)
            parts[axis] = got
            notes += why
        used = sum(len(v) for v in parts.values())
        rest = max(0, a.total - used)
        other, why2 = take(pool, OTHER, rest, rng_i)
        notes += why2

        pairs = []
        for axis, items in parts.items():
            pairs += [{"prompt": "问：" + it["q"] + "\n答：", "answer": it["a"]} for it in items]
        pairs += [{"prompt": "问：" + it["q"] + "\n答：", "answer": it["a"]} for it in other]
        pairs += replay
        rng_i.shuffle(pairs)
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps({"sft": pairs}, ensure_ascii=False), encoding="utf-8")

        #: 自检：实际比例 vs 目标比例（**分母用整锅**，不是只用四类）——
        #: 否则"凑不够的部分被倒进 OTHER"这件事会被藏起来，看着像达标了。
        denom = max(1, len(pairs) - len(replay))
        actual = {k: len(v) / denom for k, v in parts.items()}
        drift = {k: round(actual[k] - prop[k], 3) for k in prop}
        report[name] = {"want": prop, "actual": {k: round(v, 3) for k, v in actual.items()},
                        "drift": drift, "n": len(pairs), "notes": notes}
        flag = " " if max(abs(x) for x in drift.values()) <= 0.03 else "⚠"
        print(f"{flag} {name:10s} 条数 {len(pairs):5d}（含 replay {len(replay)}）· 实际 "
              + " ".join(f"{k}={actual[k]:.2f}" for k in prop)
              + ("" if flag == " " else f"  ← 与目标偏离 {drift}"))
        for n in notes:
            print(f"    · {n}")
    (out_dir / "recipes.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print(f"\n→ {out_dir}（每组一个 .json，`recipes.json` 记目标/实际/偏差）")
    print("跑法（GPU 空出来时）：同一 init、同样步数，只换 --data ⇒ 比例是唯一变量")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
