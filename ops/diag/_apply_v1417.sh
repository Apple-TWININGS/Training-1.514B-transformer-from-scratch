#!/bin/bash
# v14.17 落位：权重表 + config 版本号（**不启动训练**）
set -u
PY=${HOME}/miniconda3/bin/python
V21=${HOME}/v21
cd ${HOME}/repo || exit 1
LOG=${HOME}/_v1417_apply.log
exec > >(tee -a "$LOG") 2>&1
echo "########## v14.17 落位 $(date '+%F %T') ##########"

echo
echo "=== 1. 备份现行权重表 ==="
if [ -f "$V21/v21_profiles_v3.v1416.json" ]; then
  echo "  v1416 备份已存在，跳过备份"
else
  cp -a "$V21/v21_profiles_v3.json" "$V21/v21_profiles_v3.v1416.json"
  echo "  v21_profiles_v3.json -> v21_profiles_v3.v1416.json"
fi

echo
echo "=== 2. 换成 v14.17（实测 + 全局偏移口径）==="
if [ ! -f "$V21/v21_profiles_v3.v1417.json" ]; then echo "  ❌ 缺 v1417 文件"; exit 11; fi
mv "$V21/v21_profiles_v3.v1417.json" "$V21/v21_profiles_v3.json"
"$PY" -c "
import json
d=json.load(open('$V21/v21_profiles_v3.json'))
print('  条数 =', len(d))
print('  zh_extra =', d['zh_extra']['masked_tokens'])
print('  news     =', d['news']['masked_tokens'])
print('  megamath =', d['megamath']['masked_tokens'])
print('  md_math  =', d['md_math']['masked_tokens'])
"

echo
echo "=== 3. config 版本号 v14.16 -> v14.17 ==="
cp -a config-1_5b.yaml config-1_5b.yaml.v1416
"$PY" - <<'PYEOF'
import pathlib
import yaml

p = pathlib.Path("${HOME}/repo/config-1_5b.yaml")
d = yaml.safe_load(p.read_text(encoding="utf-8"))
assert d["meta"]["quota"] == "v14.16", d["meta"]["quota"]
s = p.read_text(encoding="utf-8")
old = "  quota: v14.16"
new = "  quota: v14.17"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
#: quota_note 追加 v14.17 说明（保留原文，不删历史）
lines = s.splitlines()
for i, ln in enumerate(lines):
    if ln.startswith("  quota_note:"):
        lines[i] = ("  quota_note: 'v14.17: profiles_v3 换成实测口径（全局篇偏移 + 亚64过滤）。"
                    "相对 v14.16 有 14 条变化：megamath 750->3338M、md_math 14.6->2.8M、"
                    "math_numina 356.8->58.4M、novel 149.3->510.4M、zh_extra 0->358M、"
                    "news 0->235M、dl_code 4501->2698M 等；桶内最高轮数 12.95->0.68。'\n"
                    "    #: 上一版（v14.16）说明保留在 config-1_5b.yaml.v1416 与 git 历史里")
        break
p.write_text("\n".join(lines) + "\n", encoding="utf-8")
d2 = yaml.safe_load(p.read_text(encoding="utf-8"))
assert d2["meta"]["quota"] == "v14.17", d2["meta"]["quota"]
assert d2["train"]["tokens"] == 31_000_000_000
assert d2["train"]["mix"]["decay"]["math"] == 1.5
print("  config 现在 quota =", d2["meta"]["quota"], "· tokens =", d2["train"]["tokens"])
PYEOF

echo
echo "=== 4. 掩码偏移表就位情况 ==="
echo "  offsets.json 数量 = $(find $V21/masks -name offsets.json | wc -l)"

echo
echo "=== 5. 采样器补丁就位 ==="
grep -c '_mask_slice' ops/corpus/_masked_sampler.py | sed 's/^/  _mask_slice 出现次数 /'
ls -la ops/corpus/_masked_sampler.py.bak20261106 2>/dev/null | sed 's/^/  备份 /'

echo
echo "########## 落位完成，下一步：跑闸门 ##########"
