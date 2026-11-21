# -*- coding: utf-8 -*-
"""显式分数表 + 台账（更可靠的 keep/delete 建议）"""
import pathlib

R = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch")

#: 文件名片段 → 610 分（来自 board610.json 与历史记录）
SCORES = {
    "soft_v5": 209, "sft_v4": 209, "sft_v3": 200, "v6d": 198, "sft_v5": 191, "sft_v1": 187,
    "ms5": 168, "ms14": 165, "ms11": 161, "ms10": 160, "ms9": 160, "gen": 128,
    "s16_arm11": 139, "s16_arm8": 130, "m500l_s16": 0, "m500l_repair": 0,
}
#: 每组保留数
KEEP = {"1p5b": 4, "armB": 2, "m500l": 2, "S16_arms": 2, "n336": 1,
        "XL336补课": 1, "Baseline": 1, "lesson": 1, "31b": 1, "31b_vault": 0}


def score_of(name: str) -> int:
    low = name.lower()
    best = 0
    for k, v in SCORES.items():
        if k in low:
            best = max(best, v)
    return best


def main() -> None:
    root = pathlib.Path(r"E:\checkpoints")
    groups = {}
    for f in root.rglob("*"):
        if f.is_file() and f.suffix in (".pt", ".safetensors") and f.stat().st_size > 100e6:
            groups.setdefault(f.relative_to(root).parts[0], []).append(f)

    keep_gb = del_gb = 0
    dels = []
    print(f"{'文件':<50}{'GB':>6}{'分':>5}  判定")
    for g, files in sorted(groups.items()):
        files.sort(key=lambda f: (-score_of(f.name), -f.stat().st_size))
        for i, f in enumerate(files):
            gb = f.stat().st_size / 1e9
            keep = i < KEEP.get(g, 1)
            print(f"{str(f.relative_to(root))[:48]:<50}{gb:6.2f}{score_of(f.name):5d}  {'保留' if keep else '可删'}")
            if keep:
                keep_gb += gb
            else:
                del_gb += gb
                dels.append(f)
    print(f"\n保留 {keep_gb:.1f} GB · 可删 {del_gb:.1f} GB（{len(dels)} 个）")


if __name__ == "__main__":
    main()
