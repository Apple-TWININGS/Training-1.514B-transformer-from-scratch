#!/usr/bin/env bash
# 在 002 上把候选池逐文件跑执行验证，产出干净子集。
# 用法：bash ops/sft/_verify_all_002.sh [jobs]
set -u
cd ${HOME}/code_sft_v3
JOBS=${1:-32}
mkdir -p work/clean work/reports
shopt -s nullglob
for f in .cache/code_sft_v2/raw_*.jsonl .cache/code_sft_v2/legacy_fixed.jsonl; do
  b=$(basename "$f" .jsonl)
  echo "=== verify $b ==="
  python3 ops/sft/_verify_code_sft.py --data "$f" --jobs "$JOBS" \
      --write-clean "work/clean/${b}.jsonl" --report "work/reports/${b}.json" \
      2>&1 | tail -18
done
echo "=== 汇总 ==="
python3 - <<'PY'
import json, glob, collections
tot = collections.Counter(); ok = collections.Counter()
for p in glob.glob('work/reports/*.json'):
    d = json.load(open(p))
    for k, v in d['by_lang'].items():
        tot[k] += v
    for k, v in d['exec'].items():
        pass
    okname = p.split('/')[-1].replace('.json','')
    print(f"{okname}: total={d['total']} ok={d['ok']} rate={d['rate']}")
PY
