#!/bin/bash
# 002：看 v21 计划里的新 profile 与掩码覆盖
set -u
echo '== v21 目录 =='
ls -l /root/autodl-tmp/corpus-v21/ | tail -n +2
echo '== 各目录 state.json =='
for d in /root/autodl-tmp/corpus-v21/*/; do
  n=$(basename "$d")
  [ -f "$d/state.json" ] && echo "  有 $n" || echo "  无 $n"
done
echo '== 掩码目录数 =='
ls -d /root/v21/masks/*/ 2>/dev/null | wc -l
echo '== 计划里的 new_profiles =='
/root/miniconda3/bin/python - <<'EOF'
import json
p = json.load(open('/root/v21/v21_plan.json', encoding='utf-8'))
print(' buckets:', list(p['buckets']))
print(' new_profiles:', [(x['profile'], x['tokens']) for x in p.get('new_profiles', [])])
zw = p['buckets'].get('zh_web', {})
print(' zh_web allocated', f"{zw.get('allocated',0)/1e9:.2f}B")
for e in zw.get('profiles', []):
    print(f"   {e['profile']:<18}{e['quota']/1e9:6.3f}B  掩码={'有' if e['mask'] else '无'}  keep≈{e['keep_rate']}")
EOF
