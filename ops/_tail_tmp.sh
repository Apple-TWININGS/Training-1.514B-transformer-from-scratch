set -u
tail -n 6 ${CKPT_DIR}/n336/N336.jsonl 2>/dev/null || echo '@@MISSING'
