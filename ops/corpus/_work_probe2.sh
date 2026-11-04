#!/bin/bash
set -u
echo '== who =='
hostname
whoami
uname -s 2>/dev/null
echo '== home =='
ls -la "$HOME" 2>/dev/null | head -20
echo '== ports =='
if command -v ss >/dev/null 2>&1; then ss -ltn 2>/dev/null | head -12; else netstat -ltn 2>/dev/null | head -12; fi
echo '== repo? =='
for d in "$HOME/repo" "$HOME/checkpoints" "$HOME/Training-a-transformer-from-scratch" /mnt/d/my_projects/Training-a-transformer-from-scratch; do
  if [ -d "$d" ]; then echo "存在 $d"; fi
done
