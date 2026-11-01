#!/bin/bash
# ① 先检查：models 里到底有什么、待删项是否安全
# ② 再删
set -u
T=/root/autodl-tmp

echo "════════ ① models（33G）清单 ════════"
for d in $T/models/*/; do
  [ -d "$d" ] || continue
  sz=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
  n=$(find "$d" -type f 2>/dev/null | wc -l)
  printf "  %-40s %6s  %4d files\n" "$(basename $d)" "$sz" "$n"
done
echo "  ── 各目录里的权重文件 ──"
find $T/models -maxdepth 2 -type f \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name '*.gguf' \) -printf '%s %p\n' 2>/dev/null | sort -rn | head -12 | awk '{printf "    %6.1f GB  %s\n", $1/1e9, $2}'

echo
echo "════════ ② 待删项安全检查 ════════"

echo "── pretrain500/smoke（打算删）──"
ls -lh $T/pretrain500/smoke/*.pt 2>/dev/null | awk '{print "    "$5, $9}'
echo "    ⚠️ 这些是 150M token 冒烟实验的检查点（已证明 rep3 无判别力那次）"
echo "    ⚠️ 确认：corpus-v13 不引用它们吗？"
grep -rl 'pretrain500' $T/corpus-v13/manifest.json 2>/dev/null && echo "    ❌ 被引用！" || echo "    ✅ 未被 corpus-v13 引用"

echo
echo "── corpus-65k-v2（打算删）──"
ls -1 $T/corpus-65k-v2 2>/dev/null | head -4 | sed 's/^/    /'
echo "    ⚠️ corpus-v13 引用它吗？"
grep -c 'corpus-65k-v2' $T/corpus-v13/manifest.json 2>/dev/null || echo "    ✅ 未被引用"

echo
echo "── raw_cpp / raw_extra（打算删）──"
du -sh $T/raw_cpp $T/raw_extra 2>/dev/null | sed 's/^/    /'
echo "    ⚠️ 只在 /root/autodl-tmp 根下，corpus-v13 不引用它们"

echo
echo "════════ ③ v13 实际引用的物理路径（白名单）════════"
#: 把 v13 所有软链解析成真实路径，取前两层目录，得到「绝对不能删」的清单
python3 - <<'PY' 2>/dev/null | sort -u | sed 's/^/  ✔ /'
import pathlib, collections
T = pathlib.Path("/root/autodl-tmp")
tops = collections.Counter()
for d in (T/"corpus-v13").iterdir():
    if not d.is_dir(): continue
    for f in d.glob("*.bin"):
        if f.exists():
            real = pathlib.Path(f.resolve())
            #: 取 /root/autodl-tmp/<第一层>/<第二层>
            parts = real.parts
            try:
                i = parts.index("autodl-tmp")
                tops["/".join(parts[:i+3])] += 1
            except ValueError:
                tops[str(real.parent)] += 1
for k in tops:
    print(k)
PY

echo
echo "════════ ④ 磁盘（删除前）════════"
df -h $T | tail -1
