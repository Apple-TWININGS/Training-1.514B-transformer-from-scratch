# -*- coding: utf-8 -*-
"""Render story-probe results to Markdown."""
import json
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
RAW = REPO / ".cache" / "stories.json"
OUT = REPO / "docs" / "bench" / "story-probe-20261202.md"
NAMES = {
    "ours295": "ours 295", "oursV10": "ours V10", "oursPuroSFT": "Puro-2B-SFT（我们的 295 配方）",
    "extQwen7B": "Qwen2.5-7B", "extQwen15B": "Qwen2.5-1.5B",
    "extR1_15B": "R1-Distill-Qwen-1.5B", "extR1_7B": "R1-Distill-Qwen-7B",
    "extMiniCPM5": "MiniCPM5-1B",
}
FLAGS = {
    "ours295": ("崩", "初稿 67–165 字，续写直接复述开头；没有进入故事"),
    "oursV10": ("崩", "初稿 67–73 字，续写复述开头；长度和情节都没展开"),
    "oursPuroSFT": ("半崩", "火锅初稿 629 字但带标题/分节，续写重复标题重新开头；富豪续写尚可"),
    "extQwen7B": ("正常", "初稿 525/680 字，续写接得住，火锅篇还有人物质感"),
    "extQwen15B": ("正常", "初稿 947/537 字，续写稳定，富豪篇收得住"),
    "extR1_15B": ("崩", "输出是“好，用户要求……”的元叙述，不是故事；续写继续 meta"),
    "extR1_7B": ("崩", "同样把 prompt 复述成思考过程，故事本身没开始"),
    "extMiniCPM5": ("正常", "初稿 511/873 字，有场景和收尾，续写基本连贯"),
}
PROMPTS = {
    "hotpot": "请写一个 500 字左右的中文故事：一个大模型变成了人，第一次去火锅店吃毛肚。要有具体的感官细节（味道、声音、触感），结尾停在一个动作上，不要总结、不要喊口号。",
    "rich": "请写一个 500 字左右的中文故事：一个福布斯富豪的烦恼。要具体、克制，有一个小反转，不要写成鸡汤或成功学。",
}
CONT = "请从刚才停下的地方接着写 300 字，人物和场景保持一致，不要总结，也不要重新开头。"


def main() -> None:
    data = json.loads(RAW.read_text(encoding="utf-8"))
    lines = ["# 故事测试：火锅毛肚 + 福布斯富豪的烦恼（2026-12-02）", "",
             "每个模型写两题，各给一次续写指令。greedy，max_new=700（续写 500）。",
             "续写指令：" + f"“{CONT}”", "",
             "| 模型 | 火锅 | 富豪 | 续写表现 |", "|---|---:|---:|---|"]
    for key in NAMES:
        if key not in data:
            continue
        v = data[key]
        h, r = v["hotpot"], v["rich"]
        flag, note = FLAGS.get(key, ("?", ""))
        lines.append(f"| {NAMES[key]} | {len(h['initial'])} / {len(h['continuation'])} | "
                     f"{len(r['initial'])} / {len(r['continuation'])} | **{flag}**：{note} |")
    lines += ["", "> 长度单位：字；格式为“初稿 / 续写”。", ""]

    for key, name in NAMES.items():
        if key not in data:
            continue
        lines += [f"## {name}", ""]
        for pkey, ptitle in [("hotpot", "火锅毛肚"), ("rich", "福布斯富豪的烦恼")]:
            item = data[key][pkey]
            lines += [f"### {ptitle}", "", "**初稿**", "", item["initial"].strip(), "",
                      "**续写**", "", item["continuation"].strip(), ""]

    lines += ["## 结论", "",
              "- **写长故事是 1.5B 的硬伤**：295/V10 两题的“初稿”只有 67–165 字，续写还把开头复述一遍，等于没进入叙事；Puro-2B-SFT 能到 600 字但带标题/分节，续写重复标题。",
              "- **R1 不适合直接写故事**：它会先输出“好，用户要求……”的思考过程，把 prompt 复述一遍，故事本身没开始；续写继续 meta。",
              "- **外部 Qwen / MiniCPM5 正常**：Qwen2.5-7B、Qwen2.5-1.5B、MiniCPM5-1B 都能写完 500 字并接住续写；Qwen7B 的火锅篇人物质感最好。",
              "- 结论：**故事能力不是靠 610 分数线性迁移的**；我们的 SFT 把模型压成了短答/作文腔，长文生成需要单独的数据和更长上下文训练。",
              ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("saved", OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
