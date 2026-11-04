#!/bin/bash
#: 002 删除：只删核对过「已被 v20 完全覆盖」或「纯中间产物」的东西
set -u
echo "=== 删除前 ==="
df -h /root/autodl-tmp | tail -1

# ① code-v20：36 分片 / 10,043,724,557 token，与 v20 的 code_sc 逐字节一致（已核对）
echo
echo "① code-v20 → $(du -sh /root/autodl-tmp/code-v20 2>/dev/null | cut -f1)"
rm -rf --one-file-system -- /root/autodl-tmp/code-v20
echo "   已删"

# ② v19_add：合计与 v20 的 add_1027 完全一致（已核对）
echo
echo "② v19_add → $(du -sh /root/autodl-tmp/v19_add 2>/dev/null | cut -f1)"
rm -rf --one-file-system -- /root/autodl-tmp/v19_add
echo "   已删"

# ③ 中间产物：002 侧的 amt 残留（入库已搬到 worker）、xdedup 派生数据（结论已取回本地）、旧日志
echo
echo "③ 中间产物"
du -sh /root/amt /root/xdedup 2>/dev/null
rm -rf -- /root/amt /root/xdedup
rm -f /root/_auditB 2>/dev/null
find /root -maxdepth 1 -name '*.log' -newermt '2026-10-20' -delete 2>/dev/null
echo "   已删"

echo
echo "=== 删除后 ==="
df -h /root/autodl-tmp | tail -1
echo
echo "=== v20 完整性复查（删了源目录，确认语料本体没动）==="
/root/miniconda3/bin/python - <<'PY'
import json, pathlib
T = pathlib.Path("/root/autodl-tmp/corpus-v20")
m = json.load(open(T / "manifest.json"))
bad = 0
tot = 0
for p, info in m["profiles"].items():
    for s in info["shards"]:
        f = T / p / s["file"]
        if not f.exists():
            print(f"  ❌ 缺 {p}/{s['file']}"); bad += 1; continue
        if f.stat().st_size != int(s.get("bytes") or s["tokens"] * 2):
            print(f"  ❌ 尺寸不符 {p}/{s['file']}"); bad += 1
        tot += s["tokens"]
print(f"  profile {len(m['profiles'])} · 分片 {sum(len(v['shards']) for v in m['profiles'].values())}")
print(f"  记账 {m['total_train_tokens']:,} · 实查 {tot:,} · 坏 {bad}")
print("  判定:", "✅ 完整" if bad == 0 and tot == m["total_train_tokens"] else "❌ 有问题")
PY
