set -u
mkdir -p /root/autodl-tmp/_v13work/code /root/autodl-tmp/_v13work/fp /root/autodl-tmp/_v13work/log
ls -la /root/autodl-tmp/_v13work/
echo "=== search for any surviving fp npy anywhere (excluding corpus dirs) ==="
find /root /root/autodl-tmp -maxdepth 3 -type d \( -name "fp*" -o -name "*fp64*" \) 2>/dev/null | head -40
echo "--- npy counts ---"
for d in $(find /root /root/autodl-tmp -maxdepth 3 -type d \( -name "fp*" \) 2>/dev/null); do echo "$d : $(ls $d 2>/dev/null | wc -l) files, live=$(find $d -maxdepth 1 -name '*.npy' -type f 2>/dev/null | wc -l)"; done
echo "=== corpus-v11 / v12 dirs present? ==="
ls -d /root/autodl-tmp/corpus-v1* /root/autodl-tmp/corpus-md* 2>/dev/null
echo "=== disk of fpv10 (may be dangling links) ==="
du -sh /root/autodl-tmp/_v10work/fpv10 2>/dev/null
ls -la /root/autodl-tmp/_v10work/fpv10 | head -8
echo "=== any leftover logs about v11/v12 gates ==="
ls -lat /root/autodl-tmp/*.json /root/autodl-tmp/*.md 2>/dev/null | head -20
