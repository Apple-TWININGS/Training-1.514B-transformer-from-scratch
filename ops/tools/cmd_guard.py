# -*- coding: utf-8 -*-
"""cmd_guard —— 「破坏性命令」挡板的**单一来源**。

谁在用（两处，行为不同但判据必须一致）：
  · `pet.py`  桌宠：命中的命令**弹确认**，人点同意才跑（有 GUI，问得到人）。
  · `chatroom.py` 中枢：命中的命令**直接拒绝**、不执行（headless 服务，没有对话框可问，
    所以它连「问一下」这条路都没有 —— 拒绝是它唯一诚实的选择）。

为什么抽成一个模块：这两处一旦各留一份拷贝就会漂移，而漂移的后果不是「少弹一次确认」，
是「中枢那边放跑一条」。判据只有一个，两个调用方各自决定命中之后怎么办。

⚠️ 这是**减速带，不是边界**：它读的是命令文本，绕过的写法很多（变量拼接、编码、别名、
把动词写进脚本文件再执行）。它的目的是「别让一条顺手写下的 del 悄无声息地跑掉」，
不是「拦住所有破坏性命令」。要真边界只能靠权限隔离，不是正则。

工具：`tools/test_shell_guard.py`（判据本身，含负向对照）与
`tools/test_group_shell_gate.py`（中枢确实拒绝执行，端到端）。
"""
import re

# —— 动词 / 语法层：会写盘、会删东西、会改系统状态 ——
SHELL_DESTRUCTIVE = re.compile(
    r'(?:'
    r'>>?'                                                     # 重定向 = 写文件
    r'|\b(?:del|erase|rd|rmdir|rm|unlink|format|diskpart|mkfs|dd|truncate|shred|wipe)\b'
    r'|\b(?:Remove|Clear|Set|New|Move|Rename|Copy|Stop)-(?:Item|ItemProperty|Content|ChildItem|Process|Service)\b'
    r'|\b(?:move|ren|rename|xcopy|robocopy|takeown|icacls|attrib|mklink|fsutil|vssadmin|bcdedit|cipher)\b'
    r'|\b(?:taskkill|shutdown|setx|netsh|reg|schtasks)\b'
    r'|\bgit\s+(?:reset\s+--hard|clean\s+-\w*f|checkout\s+--|\w+\s+--\s|push\s+(?:-f|--force)|branch\s+-D)'
    r')', re.I)

# —— 目标层：家目录 / 整块盘 / 系统目录（含其下任何路径）——
# 这类命令一旦跑掉，代价不是「某个文件没了」，而是「这台机器没了」。
# 存在的理由：动词常被藏在引号里（forfiles /c "cmd /c del @path"、cmd /c "rd /s /q C:\"），
# 而上面那条是在**去引号之后**的文本上匹配的，看不见它。
# 所以在原文上找目标，并要求原文里另有破坏性动词；两条都占齐才升级为「必判危险」。
SHELL_CATASTROPHIC = re.compile(
    r'(?:'
    r'%userprofile%|%homedrive%%homepath%|\$env:userprofile'
    r'|(?<![\w.])~(?:[\\/]|$|[\s"\x27])'                   # ~ / ~\ / 裸 ~(含被引号包住的)
    r'|(?<![\w.])[a-z]:[\\/]{0,2}(?=["\'\s]|$)'            # 裸盘根 C: / C:\ / C:/
    r'|[a-z]:[\\/]{1,2}(?:windows|program files(?: \(x86\))?|users|programdata)(?!\w)'
    r'|(?<![\w/\\.])/(?:root|home|etc|usr|var|bin|lib|sbin|boot)(?![\\\w])'
    r')', re.I)

# open() 的写模式：**必须在原文上匹配** —— 模式串就写在引号里，
# 先 strip_quoted 会把判据本身删掉（这个坑被 tools/test_shell_guard.py 抓到过）。
# 只认 w/a/x，不认 r：open('f','r') 是读，不该拦。
PY_WRITE_OPEN = re.compile(r"""\bopen\s*\([^)]*,\s*['\"][wax]""", re.I)

# 其余会写盘 / 删东西 / 任意执行的调用。在去引号后的文本上匹配，
# 避免 print("os.remove 是个函数") 这类误判。同样只是减速带。
PY_DESTRUCTIVE = re.compile(
    r'(?:'
    r'\bos\.(?:remove|unlink|rmdir|removedirs|rename|replace|truncate|system|popen)\b'
    r'|\bshutil\.(?:rmtree|move|copy|copyfile|copytree|make_archive)\b'
    r'|\.\s*(?:unlink|write_text|write_bytes|rmdir|rename|replace|touch)\s*\('
    r'|\bsubprocess\.'
    r'|\b(?:eval|exec|compile)\s*\('
    r')', re.I)


# —— 内联代码形状：真正要做的事被包在引号里 ——
# 2026-11-03 实测的洞：下面这些命令 **全部放行**（判据当时只看去引号后的文本，
# 而载荷恰恰就在引号里）：
#     python -c 'import os; os.remove("x.txt")'
#     powershell -Command "Remove-Item x.txt -Force"
#     cmd /c "del x.txt"
#     forfiles /c "cmd /c del @path"
# 只在**识别出这个形状**时才回原文上判，日常命令不进入这条分支，
# 所以 `python -c "print(1>2)"` 里那个 `>` 不会再把整条命令判成破坏性。
INLINE_EXEC = re.compile(
    r'(?:'
    r'\b(?:python[0-9.]*|py)\s+-c\b'
    r'|\bpwsh(?:\.exe)?\b[^\n]*?[-\s]command\b'
    r'|\bpowershell(?:\.exe)?\b[^\n]*?[-\s](?:command|encodedcommand)\b'
    r'|\bcmd(?:\.exe)?\s+/c\b'
    r'|\b(?:bash|sh|zsh)\s+-c\b'
    r'|\bforfiles\b[^\n]*?/c\b'
    r')', re.I)

# SHELL_DESTRUCTIVE 去掉"重定向"那一条：内联载荷里 `print(1>2)` 的 `>` 不是写盘。
_INLINE_VERBS = re.compile(
    r'(?:'
    r'\b(?:del|erase|rd|rmdir|rm|unlink|format|diskpart|mkfs|dd|truncate|shred|wipe)\b'
    r'|\b(?:Remove|Clear|Set|New|Move|Rename|Copy|Stop)-(?:Item|ItemProperty|Content|ChildItem|Process|Service)\b'
    r'|\b(?:move|ren|rename|xcopy|robocopy|takeown|icacls|attrib|mklink|fsutil|vssadmin|bcdedit|cipher)\b'
    r'|\b(?:taskkill|shutdown|setx|netsh|reg|schtasks)\b'
    r'|\bgit\s+(?:reset\s+--hard|clean\s+-\w*f|checkout\s+--|\w+\s+--\s|push\s+(?:-f|--force)|branch\s+-D)'
    r')', re.I)


def strip_quoted(cmd):
    """把引号里的内容挖掉再匹配，避免 python -c "print(1>2)" 这类误判。"""
    return re.sub(r'"[^"]*"|\'[^\']*\'', ' ', cmd or '')


def inline_payload_hit(cmd):
    """内联代码形状里，引号内的载荷是否在干破坏性的事。"""
    return bool(_INLINE_VERBS.search(cmd)
                or PY_DESTRUCTIVE.search(cmd)
                or PY_WRITE_OPEN.search(cmd))


def shell_hit(cmd):
    """返回命中的原因（空串 = 没命中）。给对话框/拒绝理由用得上，不必只说「危险」。"""
    if not cmd:
        return ''
    if SHELL_DESTRUCTIVE.search(strip_quoted(cmd)):
        return '这条命令会写盘 / 删东西 / 改系统状态'
    if SHELL_CATASTROPHIC.search(cmd) and SHELL_DESTRUCTIVE.search(cmd):
        return '这条命令的目标是家目录 / 盘根 / 系统目录（动词藏在引号里也照样认）'
    if INLINE_EXEC.search(cmd) and inline_payload_hit(cmd):
        return ('这条命令把破坏性动作藏在引号里执行'
                '（-c / -Command / cmd /c / forfiles /c 这类形状）')
    return ''


def is_destructive_shell(cmd):
    """这条 shell 命令是否属于「写盘/破坏」类。"""
    return bool(shell_hit(cmd))


def is_destructive_python(code):
    """这段 Python 是否含写盘/删除/任意执行调用。

    两段分开匹配：open() 的写模式串在引号里，必须在原文上找；
    其余 API 名去掉引号内容后再找，避开字符串字面量里的误判。
    """
    if not code:
        return False
    if PY_WRITE_OPEN.search(code):
        return True
    return bool(PY_DESTRUCTIVE.search(strip_quoted(code)))
