#!/bin/bash
set -u
cd ${CKPT_DIR}/_v10work
FP9=${CKPT_DIR}/_v9work/fp9
mkdir -p fpv9 fpv10

# fp9 里 java_residual 是第二轮 trim（01:55）之前算的，可能过期 -> 一律重算
ls -la $FP9/java_residual.npy
stat -c '%y %n' ${CKPT_DIR}/corpus-v9/java_residual/java_residual.bin

# --- fpv9: 52 个软链 + java 重算 ---
${HOME}/miniconda3/bin/python - <<'PY'
import json, os
S9='${CKPT_DIR}/corpus-v9'; FP9='${CKPT_DIR}/_v9work/fp9'
V9='${CKPT_DIR}/_v10work/fpv9'; V10='${CKPT_DIR}/_v10work/fpv10'
man9=json.load(open(S9+'/manifest.json'))
names=sorted(man9['profiles'])
shards=[n for n in names if n.startswith(('za__','zn__'))]
# fpv9: 除了 java_residual 全部复用 fp9
for n in names:
    if n=='java_residual': continue
    d=os.path.join(V9,n+'.npy')
    if not os.path.exists(d): os.symlink(os.path.join(FP9,n+'.npy'), d)
# fpv10: 25 个未改动的 profile 复用 fp9（v10 里它们就是 v9 的同一个文件）
for n in names:
    if n in shards: continue
    d=os.path.join(V10,n+'.npy')
    if not os.path.exists(d): os.symlink(os.path.join(FP9,n+'.npy'), d)
print('fpv9 links ok:', len(os.listdir(V9)))
print('fpv10 links ok:', len(os.listdir(V10)), '(28 个 za/zn 待算)')
PY
echo "=== v9 fp ==="
${HOME}/miniconda3/bin/python -u code/resid.py fp ${CKPT_DIR}/corpus-v9 ${CKPT_DIR}/_v10work/fpv9 2>&1 | tail -60
