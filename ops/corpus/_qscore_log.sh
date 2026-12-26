#!/bin/bash
set -u
echo '=== pilot log ==='
cat ${HOME}/_qscore_pilot.log
echo
echo '=== 目录全貌 ==='
ls -la ${HOME} | head -40
