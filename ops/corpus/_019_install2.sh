#!/bin/bash
set -u
echo '=== apt update（只更新索引，30s 超时） ==='
timeout 90 apt-get update -o Acquire::http::Timeout=15 2>&1 | tail -3
echo '=== 再试 sshpass ==='
(DEBIAN_FRONTEND=noninteractive apt-get install -y sshpass 2>&1 | tail -3) || true
command -v sshpass || echo 'still no sshpass'
echo '=== 工具兜底 ==='
command -v gcc cc expect python3 perl nc socat 2>/dev/null
