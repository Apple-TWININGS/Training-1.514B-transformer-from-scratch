# -*- coding: utf-8 -*-
"""019 清理盘点（只列清单，不删）。"""
from __future__ import annotations

import subprocess


def sh(cmd: str, limit: int = 6000) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=180)
        return (r.stdout + r.stderr)[:limit]
    except Exception as ex:
        return f"ERR {ex}"


print("== 磁盘 ==")
print(sh("df -h / /root/autodl-tmp 2>/dev/null | tail -3"))
print("== autodl-tmp 顶层 ==")
print(sh("du -sh /root/autodl-tmp/* 2>/dev/null | sort -h | tail -25"))
print("== /root 顶层 ==")
print(sh("du -sh /root/* 2>/dev/null | sort -h | tail -12"))
print("== 大文件 top40（>500M） ==")
print(sh("find /root/autodl-tmp -maxdepth 5 -type f -size +500M -printf '%10s %TY-%Tm-%Td %TH:%TM %p\\n' 2>/dev/null | sort -n | tail -40"))
print("== 旧日志 top15 ==")
print(sh("find /root /root/autodl-tmp -maxdepth 3 -type f \\( -name '*.log' -o -name '*.out' \\) -size +50M -printf '%10s %TY-%Tm-%Td %p\\n' 2>/dev/null | sort -n | tail -15"))
print("== /tmp ==")
print(sh("du -sh /tmp/* 2>/dev/null | sort -h | tail -8"))
