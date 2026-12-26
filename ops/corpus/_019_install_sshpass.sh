#!/bin/bash
set -u
echo '=== python ==='
command -v python3; command -v python; ls -d ${HOME}/miniconda3 2>/dev/null || echo 'no miniconda'
echo '=== apt install sshpass ==='
(DEBIAN_FRONTEND=noninteractive apt-get install -y sshpass 2>&1 | tail -4) || echo 'apt failed'
command -v sshpass && sshpass -V 2>&1 | head -1
