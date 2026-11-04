#!/bin/bash
# 002：把本机公钥加进 authorized_keys（之后可以走原生 scp/ssh，比 paramiko 快几十倍）
set -u
mkdir -p /root/.ssh && chmod 700 /root/.ssh
PUB=/root/_dsh_002_key.pub
touch /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys
if grep -qF "$(cat $PUB)" /root/.ssh/authorized_keys; then
  echo '公钥已存在'
else
  cat "$PUB" >> /root/.ssh/authorized_keys
  echo '公钥已追加'
fi
grep -c 'ssh-ed25519' /root/.ssh/authorized_keys
