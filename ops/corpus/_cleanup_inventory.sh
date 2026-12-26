#!/bin/bash
#: 002 上的删除候选盘点（只读，不动任何东西）
echo "=== 盘 ==="
df -h ${CKPT_DIR} | tail -1

echo
echo "=== 候选 1：code-v20（代码语料暂存区，已切进 v20 的 code_sc）==="
du -sh ${CKPT_DIR}/code-v20 2>/dev/null
ls ${CKPT_DIR}/code-v20/*.bin 2>/dev/null | wc -l
echo "  v20 里的 code_sc："
ls ${CKPT_DIR}/corpus-v20/code_sc/*.bin 2>/dev/null | wc -l
${HOME}/miniconda3/bin/python - <<'PY'
import json, pathlib
m = json.load(open("${CKPT_DIR}/corpus-v20/manifest.json"))
cs = m["profiles"].get("code_sc", {})
print(f"  manifest 记 code_sc：{cs.get('train_tokens',0):,} token · {len(cs.get('shards',[]))} 分片")
#: 校验：v20/code_sc 的实际字节 == 记账
tot = sum(b.stat().st_size for b in pathlib.Path("${CKPT_DIR}/corpus-v20/code_sc").glob("*.bin"))
print(f"  磁盘实际：{tot//2:,} token {'✅ 与记账一致' if tot//2 == cs.get('train_tokens') else '❌ 不一致，先别删'}")
PY

echo
echo "=== 候选 2：corpus-v18（v19/v20 硬链了它，删目录不等于释放）==="
du -sh ${CKPT_DIR}/corpus-v18 2>/dev/null
echo "  统计 corpus-v18 里「只被自己引用」的文件（硬链数=1）："
find ${CKPT_DIR}/corpus-v18 -name '*.bin' -type f -links 1 -printf '%s\n' 2>/dev/null | awk '{s+=$1; n++} END {printf "    %d 个文件 / %.2f GB（这些删了才真释放）\n", n, s/1e9}'

echo
echo "=== 候选 3：临时目录与日志 ==="
du -sh ${HOME}/xdedup ${HOME}/amt ${HOME}/dedup_code 2>/dev/null
ls -la ${HOME}/*.log 2>/dev/null | awk '{s+=$5} END {printf "  ${HOME}/*.log 合计 %.1f MB\n", s/1e6}'
ls ${HOME}/doc_*.log ${HOME}/_slice_*.log 2>/dev/null | wc -l

echo
echo "=== 候选 4：旧语料 / 未使用的 profile 目录 ==="
ls -d ${CKPT_DIR}/*/ | head -20
