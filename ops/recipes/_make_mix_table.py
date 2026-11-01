# -*- coding: utf-8 -*-
"""从 manifest 生成 1B 的 **语料配比表**（`--mix` 可直接用）。

为什么要单独算：`--mix` 的权重是**按 profile 名**给的，而语料要按"路"归到
中/英/代码/数学/合成/工具/叙事/其它 八类里（v20 的 78 个 profile 中，`ROUTE` 只显式登记了 39 个，
没登记的（如新增的 `code_sc`）都会落进「其它」）；每一类再受两个硬约束限制：
    ① 目标配比（中 35 / 英 20 / 代码 20 / 数学 8 / 合成 4 / 工具 3 / 叙事 8 / 其它 2）；
    ② **每源 epochs ≤ 4**（缺的那一路只能重复采到 4 遍，再缺就得补数据）。
输出：
    docs/gpu-training/语料配比表.md（人看的）
    docs/_mix_spec.txt（可直接粘到 --mix 的字符串）
"""
from __future__ import annotations

import json
import pathlib

MAN = pathlib.Path("docs/_manifest_current.json")
OUT_MD = pathlib.Path("docs/gpu-training/语料配比表.md")
OUT_MIX = pathlib.Path("docs/_mix_spec.txt")

#: 目标配比（和 1B 方案一致）
TARGET = {"中文": 0.35, "英文": 0.20, "代码": 0.20, "数学": 0.08, "合成": 0.04,
          "工具": 0.03, "叙事": 0.08, "其它": 0.02}
MAX_EPOCHS = 4.0

#: profile → 路
ROUTE = {
    "zh": "中文", "wiki-zh": "中文", "wiki2": "中文", "news": "中文", "forum": "中文",
    "qa": "中文", "qa2": "中文", "ic2_news": "中文", "ic2_tech": "中文", "ic2_lit": "中文",
    "law": "中文", "med": "中文", "med2": "中文", "med3": "中文", "classic": "中文",
    "en": "英文", "en_plus": "英文", "en_plus3": "英文",
    "code": "代码", "ic2_code": "代码", "code_plus": "代码", "cpp_plus": "代码",
    "cpp_plus3": "代码", "java_plus": "代码", "java_plus3": "代码", "go_plus": "代码",
    "jihu_cpp": "代码", "jihu_java": "代码", "jihu_go": "代码", "jihu_c": "代码",
    "math": "数学", "math2": "数学", "mathwp": "数学", "math_plus": "数学",
    "tool": "工具", "tool2": "工具",
    "novel": "叙事", "dialogue": "叙事", "ic2_film": "叙事",
}
EXTRA = {"合成": []}   #: 合成数据目前没有进 corpus（在 SFT 里），先留空


def main() -> int:
    man = json.loads(MAN.read_text(encoding="utf-8"))
    profs = {k: v["train_tokens"] for k, v in man["profiles"].items()}
    total = sum(profs.values())

    routes: dict[str, dict[str, int]] = {}
    for p, tok in profs.items():
        r = ROUTE.get(p)
        if r is None:
            r = "其它"
        routes.setdefault(r, {})[p] = tok

    #: 预算常数写死在 20e9（20B）；现行主跑预算已定为 20.6B token（见 ops/eval/_bench_1b*.py），
    #: 这里没跟着改，要按现行预算算就改这个数。
    budget = 20e9
    lines = [f"# 语料配比表（{total/1e9:.2f}B，含每路 epochs）", "",
             f"总可用 **{total/1e9:.2f}B token / {len(profs)} 个 profile**；下表按目标 20B 的预算算。", "",
             "| 路 | 目标占比 | 目标 token | 现有 token | 需要 epochs | 结论 |",
             "|---|---:|---:|---:|---:|---|"]
    mix_parts = []
    for route, share in TARGET.items():
        want = budget * share
        have = sum(routes.get(route, {}).values())
        ep = want / have if have else float("inf")
        if have == 0:
            verdict = "**缺整路**（要么补数据，要么在 --mix 里去掉这一路）"
            ep_s = "—"
        elif ep > MAX_EPOCHS:
            verdict = f"**超上限**（最多重复 {MAX_EPOCHS:.0f} 遍，实际只能给 {have*MAX_EPOCHS/1e9:.2f}B）"
            ep_s = f"{ep:.2f}"
        else:
            verdict = "可满足"
            ep_s = f"{ep:.2f}"
        lines.append(f"| {route} | {share*100:.0f}% | {want/1e9:.2f}B | {have/1e9:.2f}B | {ep_s} | {verdict} |")
        if have:
            w = min(want, have * MAX_EPOCHS) / budget
            mix_parts.append((route, w, routes.get(route, {})))

    lines += ["", "## 建议的 `--mix`（按实际可满足量归一化）", "", "```text"]
    spec = []
    for route, w, profs_of_route in mix_parts:
        sub_total = sum(profs_of_route.values()) or 1
        for p, tok in sorted(profs_of_route.items(), key=lambda kv: -kv[1]):
            frac = w * tok / sub_total
            if frac < 1e-5:
                continue
            spec.append(f"{p}:{frac:.4f}")
    lines.append("--mix '" + ",".join(spec) + "'")
    lines += ["```", "", "## 各路明细", "", "| 路 | profile | token |", "|---|---|---:|"]
    for route in TARGET:
        for p, tok in sorted(routes.get(route, {}).items(), key=lambda kv: -kv[1]):
            lines.append(f"| {route} | `{p}` | {tok/1e9:.3f}B |")

    #: 归一化：「合成」缺整路、「其它」超上限，会让权重和 < 1，这里补回 1.0
    _tot = sum(float(x.rsplit(':', 1)[1]) for x in spec) or 1.0
    spec = [x.rsplit(':', 1)[0] + ':' + ('%.4f' % (float(x.rsplit(':', 1)[1]) / _tot)) for x in spec]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    OUT_MIX.write_text(",".join(spec), encoding="utf-8")
    print("\n".join(lines[:14]))
    print(f"\n→ {OUT_MD}\n→ {OUT_MIX}（{len(spec)} 个 profile 的 --mix）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
