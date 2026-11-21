# -*- coding: utf-8 -*-
"""删除指定权重前先存 manifest，再删除（2026-11-21）

用户指定：S16_arms 的 arm6/arm7、31b_vault/resume_000590350、armB 的 ms2–ms8 与 ms12–ms13b。
**ms5 暂缓**（armB 最高分 168/610，删前需再次确认）。
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(r"E:\checkpoints")
TARGETS = [
    "S16_arms/s16_arm6.pt",
    "S16_arms/s16_arm7.pt",
    "31b_vault/resume_000590350.pt",
    "armB/armB_S16_B200k_ms2.pt",
    "armB/armB_S16_B200k_ms3.pt",
    "armB/armB_S16_B200k_ms4.pt",
    "armB/armB_S16_B200k_ms6.pt",
    "armB/armB_S16_B200k_ms7.pt",
    "armB/armB_S16_B200k_ms8.pt",
    "armB/armB_S16_ms12.pt",
    "armB/armB_S16_ms13b.pt",
]
HOLD = ["armB/armB_S16_B200k_ms5.pt"]

manifest = []
for rel in TARGETS:
    p = (ROOT / rel).resolve()
    assert str(p).startswith(str(ROOT.resolve())), f"越界: {p}"
    if not p.exists():
        print("跳过（不存在）:", rel)
        continue
    st = p.stat()
    manifest.append({"file": rel, "bytes": st.st_size, "mtime": st.st_mtime})
    p.unlink()
    print(f"已删 {rel}  {st.st_size/1e9:.2f} GB")

out = pathlib.Path(r"C:\my_projects\Training-a-transformer-from-scratch\docs\train\deleted_ckpts_20261121.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
freed = sum(m["bytes"] for m in manifest) / 1e9
print(f"\n共删 {len(manifest)} 个 · 释放 {freed:.1f} GB · manifest → {out}")
for h in HOLD:
    print("保留待确认:", h, "（armB 最高分 168/610）")
