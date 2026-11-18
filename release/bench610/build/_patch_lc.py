from pathlib import Path
p=Path(r"C:\my_projects\Training-a-transformer-from-scratch\release\bench610\build\gen_longctx.py")
s=p.read_text(encoding="utf-8")
s=s.replace('"第 1 条 本规范适用于北辰冷链各仓的入库、在库与出库作业。",','"第 1 条 凡北辰冷链所属仓库，货物进出、存放与调拨均按本文件办理。",')
s=s.replace('"第 3 条 冷冻货物按重量计费，基础系数为每吨 18.5 元；跨区调拨加收 12%。",','"第 3 条 冷冻品计费以吨位为基数，每吨 18.5 元；涉及跨区调拨时再加收 12%。",')
s=s.replace('"第 8 条 本规范自 2026 年 3 月 1 日起执行，由运营部负责解释。",','"第 8 条 本文件自 2037 年 11 月 1 日起执行，解释权归运营部。",')
s=s.replace('f"2026-03-{10 + i % 9:02d} {hh:02d}:{rng.randint(0,59):02d} "','f"2037-11-{10 + i % 9:02d} {hh:02d}:{rng.randint(0,59):02d} "')
p.write_text(s,encoding="utf-8")
print("patched")
