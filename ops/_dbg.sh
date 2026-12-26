set -u
cd ${CKPT_DIR}/pretrain500
echo '@@M500L.jsonl'
tail -n 3 M500L.jsonl 2>/dev/null
echo '@@M500L.latest'
stat -c '%Y %s' M500L.latest.pt 2>/dev/null || echo '0 0'
echo '@@M500L.best'
cat M500L.best.json 2>/dev/null || echo '{}'
echo '@@df'
df -BG ${CKPT_DIR} | tail -1
