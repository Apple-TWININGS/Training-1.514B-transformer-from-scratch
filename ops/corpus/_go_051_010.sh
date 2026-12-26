#!/bin/bash
set -u
# 不要写 pkill -f '<脚本名>'：ssh_run.py 是把脚本内容塞进 bash -c 执行的，
# 自己的命令行里就含有那个字符串，pkill -f 会把自己杀掉（exit 1、无日志）。
cd ${HOME}
setsid nohup bash ${HOME}/_move_051_to_010.sh > ${HOME}/_move510.log 2>&1 < /dev/null &
echo "已启动 pid $!"
sleep 20
ls -l ${HOME}/_move510.log; tail -8 ${HOME}/_move510.log
