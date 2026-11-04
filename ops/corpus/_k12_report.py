"""读 010 上 k12 抽取产物并打印摘要（只读）。"""
import json
import pathlib
import sys

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/k12_out")
p = OUT / "report.json"
if not p.is_file():
    print("report.json 还没出")
    sys.exit(0)
r = json.load(open(p, encoding="utf-8"))
print(f"书 {r['books']} · 字数 {r['chars']:,} · 估 token {r['tok_est']:,} · 用时 {r['seconds']}s")
print("判定", r["by_verdict"])
for k, v in sorted(r["by_stage"].items()):
    print(f"  学段 {k:<6} {v['books']:3d} 本 {v['chars']:,} 字")
print("学科（按字数 top12）")
for k, v in sorted(r["by_subject"].items(), key=lambda kv: -kv[1]["chars"])[:12]:
    print(f"  {k:<10} {v['books']:3d} 本 {v['chars']:,} 字")
md = OUT / "md"
if md.is_dir():
    files = list(md.glob("*.md"))
    print(f"md 文件 {len(files)} 个 · 共 {sum(f.stat().st_size for f in files)/1e6:.1f} MB")
q = OUT / "ocr_queue.csv"
if q.is_file():
    lines = q.read_text(encoding="utf-8").splitlines()
    print(f"ocr_queue.csv {len(lines)-1} 条，前 5 条：")
    for ln in lines[:6]:
        print("   ", ln)
