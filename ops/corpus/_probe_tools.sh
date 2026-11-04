#!/bin/bash
set -u
echo "=== py pkgs ==="
/root/miniconda3/bin/python - <<'PY'
for m in ("paramiko", "fabric", "scp"):
    try:
        __import__(m); print(m, "OK")
    except Exception as e:
        print(m, "NO")
PY
echo "=== apt ==="
command -v apt-get && echo has-apt
echo "=== 项目目录 ==="
ls -1 /root/autodl-tmp/Training-a-transformer-from-scratch 2>/dev/null | head -12
echo "=== 磁盘 ==="
df -h /root /root/autodl-tmp 2>/dev/null | tail -2
