# -*- coding: utf-8 -*-
"""code_guard —— 写盘前的**语法门禁**：单一来源。

谁在用：
  · `chatroom.py`（中枢）：确认写入之前先过这道门，不过就不写（原本就长在这里）。
  · `pet.py`（桌宠）：`write_code_file` 与它的 `dry_run` 预演 —— 这里**原来没有这道门**，
    而 `docs/paper/§4.4` 已经写着"桌面客户端写盘前会解析可检查的文件类型"。
    文档先说了、代码没做 —— 那就是文档在撒谎；把它补上，两处共用一份判据。

为什么值得留：一次"让陈深优化 power.py"里，他的架构判断完全正确，但产出的文件里
`self._sampler` 变成了 `self._sam er` —— 文件根本无法 import。没有这道门，它会一路走到
"确认写入"，用户点一下就把坏文件写进仓库。
结论：**「Agent 改对了没有」不能只由 Agent 自己说了算**，要有在写之前就能判定的机器检查，
而且这条判据必须是机器可跑、可失败的（见 tools/test_code_guard.py）。

返回**人话问题**，没问题返回空串 —— 调用方直接把这句话当一条 tool observation 回灌给模型。
"""
import ast
import json

# 能机器判定的文件类型 -> 对应的解析方式。其余类型不做假检查（宁可不查，也不乱拦）。
SYNTAX_CHECKABLE = ('.py', '.json', '.yml', '.yaml')


def syntax_problem(name, content):
    """写盘前的语法门禁：返回人话问题，没问题返回空串。"""
    low = (name or '').lower()
    if not low.endswith(SYNTAX_CHECKABLE):
        return ''
    try:
        if low.endswith('.py'):
            try:
                ast.parse(content)
            except SyntaxError as e:
                bad = (e.text or '').strip()
                return 'Python 语法错误: 第 %s 行 %s%s' % (
                    e.lineno, e.msg, ('\n     ' + bad[:120]) if bad else '')
        elif low.endswith('.json'):
            json.loads(content)
        else:
            try:
                import yaml
                yaml.safe_load(content)
            except ImportError:
                return ''                    # 没装 pyyaml 就不阻断, 只跳过
        return ''
    except Exception as e:
        return '%s 解析失败: %s' % (name, str(e)[:160])
