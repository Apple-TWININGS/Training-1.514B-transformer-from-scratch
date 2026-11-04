#!/bin/bash
set -u
echo '=== pilot log ==='
cat /root/_qscore_pilot.log
echo
echo '=== 目录全貌 ==='
ls -la /root | head -40
