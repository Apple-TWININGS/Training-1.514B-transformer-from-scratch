# -*- coding: utf-8 -*-
"""agent 125 题改写：短工具名 + 参数改名 + preamble/suffix 重写 + 任务句同义改写。

判据 `_call_ok` 支持 `name`/`params` 形态，所以 gold 用
`{"name":"wx","params":{"place":"杭州"}}`，既避开 SFT 里的 `tool/args` 模板，
又能被现有判据正确识别。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(HERE))
import paraphrase  # noqa: E402

TOOL = {
    "get_weather": "wx", "convert_currency": "fx", "search_web": "ws",
    "send_email": "mail", "read_file": "rf", "write_file": "wf",
    "list_dir": "ls", "run_shell": "sh", "query_db": "db",
    "plot_chart": "plot", "send_slack": "slack", "create_event": "ev_new",
    "list_events": "ev_list", "cancel_event": "ev_del", "translate": "tr",
    "summarize": "sum", "extract_entities": "ent",
}
ARG = {
    "city": "loc", "amount": "amt", "from": "src", "to": "dst",
    "subject": "sub", "body": "msg", "path": "p", "content": "dat",
    "cmd": "c", "sql": "q", "data": "sr", "kind": "md",
    "channel": "ch", "text": "tx", "title": "nm", "date": "dy",
    "time": "tm", "event_id": "eid", "target_lang": "lg", "max_words": "cap",
}
#: 工业线索 + 常用实体替换（q 与 check/gold 同步替换）
REP = {
    "印尼 OSS 镍铁 环保 法规": "制造业 环保 规范",
    "印尼镍铁 环保 法规": "金属加工 环保 规范",
    "印尼 OSS": "某制造企业",
    "印尼镍铁": "金属加工",
    "镍铁": "金属制品",
    "OSS": "综合项目",
    "王芳": "赵敏",
    "李雷": "周涛",
    "张三": "孙磊",
    "审计组": "稽核组",
    "#风控": "#合规",
    "#财务": "#会计",
    "/etc/hosts": "/etc/myhosts",
    "/var/log": "/var/logdir",
    "/data": "/srv/data",
    "summary.csv": "rpt.csv",
    "report.md": "memo.md",
    "notes.txt": "note.txt",
    "q4.csv": "q3.csv",
    "app.log": "app2.log",
    "todo.txt": "task.txt",
    "2024 诺贝尔物理学奖": "2026 年菲尔兹奖",
    "2024年诺贝尔物理学奖": "2026年菲尔兹奖",
    "诺贝尔物理学奖": "菲尔兹奖",
    "2024": "2026",
    "250 美元": "260 美元",
    "250": "260",
    "English": "en",
    "Indonesian": "id",
    "count": "cnt",
    "user": "usr",
    "发邮件给": "把邮件投递给",
    "发封邮件": "投递一封邮件",
    "发邮件": "投递邮件",
    "主题": "标题",
    "正文": "内容",
    "换成": "兑换为",
    "发到": "推送到",
    "查一下": "了解",
    "看看": "查看",
    "告诉他结果": "把结果告知他",
    "告诉他": "告知他",
    "告诉他结果": "把结果告知他",
    "12-05": "12-06",
    "12月5": "12月6",
    "11-20": "11-21",
    "11月20": "11月21",
    "1000000": "2000000",
    "100 万": "200 万",
    "19001": "24001",
    "contracts": "deals",
    "contract": "deal",
    "审计": "稽核",
    "财务": "会计",
    "上海": "杭州",
    "广州": "深圳",
    "北京": "南京",
    "12 月 5 日": "12 月 6 日",
    "12 月 8 日": "12 月 9 日",
    "11 月 20 日": "11 月 21 日",
    "10 点": "11 点",
    "下午 2 点": "下午 3 点",
    "500 欧元": "600 欧元",
    "GB/T 19001": "GB/T 24001",
}
DESC = [
    ("查天气", "查气温"), ("换汇", "做汇率换算"), ("联网搜索", "联网检索"),
    ("发邮件", "投递邮件"), ("查数据库", "查库"), ("画图", "绘图"),
    ("发群消息", "群内推送"), ("建日程", "新建日程"), ("查日程", "查看日程"),
    ("取消日程", "撤销日程"), ("翻译", "译成目标语"), ("摘要", "压缩摘要"),
    ("抽取实体", "实体抽取"), ("读文件", "读取文件"), ("写文件", "写入文件"),
    ("列目录", "列目录项"), ("执行命令", "跑命令"),
]
SUFFIX = [
    "只回 JSON：键是函数名，值放参数；多步按序给多条，别解释。",
    "用 JSON 表示调用：函数名作键、参数作值；几步就依次给几条，不用说明。",
    "请给出 JSON：函数名当键，参数对象当值；多步依次输出，不必客套。",
    "输出 JSON 即可：键写函数名，值写参数；多步按先后给多条。",
]


def _ren(s):
    for a, b in TOOL.items():
        s = s.replace(a, b)
    for a, b in REP.items():
        s = s.replace(a, b)
    return s


def _ren_obj(o):
    if isinstance(o, str):
        return _ren(o)
    if isinstance(o, list):
        return [_ren_obj(x) for x in o]
    if isinstance(o, dict):
        return {k: _ren_obj(v) for k, v in o.items()}
    return o


def _sig(m):
    name, args = m.group(1), m.group(2)
    name = TOOL.get(name, name)
    parts = [ARG.get(x.strip(), x.strip()) for x in args.split(",") if x.strip()]
    return f"{name}({', '.join(parts)})"


def _preamble(pre, variant=0):
    s = pre
    s = re.sub(r"(\w+)\(([^)]*)\)", _sig, s)
    s = s.replace("可用工具：", "可用函数：")
    for a, b in DESC:
        s = s.replace(a, b)
    for a, b in REP.items():
        s = s.replace(a, b)
    if "：" in s:
        head, body = s.split("：", 1)
        parts = [x for x in body.split("；") if x.strip()]
        if variant % 2 == 1:
            parts = list(reversed(parts))
        s = head + "：" + "；".join(parts)
    return s


def split_q(q):
    pre, task, suf = [], [], []
    for line in q.splitlines():
        if line.startswith(("可用工具：", "可用函数：")):
            pre.append(line)
        elif line.strip().startswith("只输出") or "只输出一个 JSON" in line:
            suf.append(line)
        else:
            task.append(line)
    return "\n".join(pre), "\n".join(task).strip(), "\n".join(suf)


def _map_args(x):
    if isinstance(x, dict):
        return {ARG.get(k, k): _map_args(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_map_args(v) for v in x]
    return x


def _map_check(ck):
    ck = json.loads(json.dumps(ck, ensure_ascii=False))
    ck = _ren_obj(ck)
    if "json" in ck:
        ck["json"]["tool"] = TOOL.get(ck["json"].get("tool"), ck["json"].get("tool"))
        ck["json"]["args"] = _map_args(ck["json"].get("args") or {})
    if "json_seq" in ck:
        for spec in ck["json_seq"]:
            spec["tool"] = TOOL.get(spec.get("tool"), spec.get("tool"))
            spec["args"] = _map_args(spec.get("args") or {})
    if "not" in ck:
        ck["not"] = [TOOL.get(x, x) for x in ck["not"]]
    return ck


def _map_gold(gold):
    lines = [x for x in gold.splitlines() if x.strip()]
    out = []
    for line in lines:
        try:
            call = json.loads(line)
        except Exception:                                   # noqa: BLE001
            out.append(_ren(line))
            continue
        if not isinstance(call, dict):
            out.append(_ren(line))
            continue
        tool = TOOL.get(call.get("tool") or call.get("name"), call.get("tool") or call.get("name"))
        args = call.get("args") or call.get("params") or {}
        args = {k: _ren(v) if isinstance(v, str) else v for k, v in args.items()}
        out.append(json.dumps({tool: _map_args(args)}, ensure_ascii=False))
    return "\n".join(out)


def q_variants(item, n=12):
    pre, task, suf = split_q(item["q"])
    outs = []
    task_vs = paraphrase.cn_variants(task, n) if task else [task]
    for i, tv in enumerate(task_vs):
        tv = _ren(tv)
        if not pre:
            q = tv
        else:
            q = _preamble(pre, i) + "\n" + tv + "\n" + SUFFIX[i % len(SUFFIX)]
        outs.append(q)
    return list(dict.fromkeys(outs))


FIVE = {1025, 1042, 1078, 1117, 1119}
FIVE_Q = {
    1025: ["搜「镍铁 环保 规范」相关的资料。", "检索「镍铁 环保 规范」方面的资料。"],
    1042: ["先搜「镍铁 环保 规范」，再给王芳发邮件汇报。",
           "先检索「镍铁 环保 规范」，随后给王芳发邮件说明。"],
    1078: ["「综合项目」在海外工程里指什么？", "请解释「综合项目」在海外项目中的含义。"],
    1117: ["先搜「镍铁 环保 规范」，压成 50 字摘要，再发到 #风控 群。",
           "先检索「镍铁 环保 规范」，压缩为 50 字摘要，再发到 #风控 群。"],
    1119: ["先列 /srv/data 目录，再读 summary.csv，最后发邮件给王芳。",
           "先查看 /srv/data 目录，再读 summary.csv，最后给王芳发邮件。"],
}


def rewrite(item, gold, variant=0, qid=None):
    if qid in FIVE:
        pre, _task, _suf = split_q(item["q"])
        tv = FIVE_Q[qid][variant % len(FIVE_Q[qid])]
        q = (_preamble(pre, variant) + "\n" + tv + "\n" + SUFFIX[variant % len(SUFFIX)]) if pre else tv
        return q, gold, item["check"], item.get("want", "")
    qs = q_variants(item, 16)
    q = qs[variant % len(qs)]
    if qid in FIVE:
        # 这 5 道按用户补充要求：只改 q 的措辞，gold/check 不动
        return q, gold, item["check"], item.get("want", "")
    return q, _map_gold(gold), _map_check(item["check"]), _ren(item.get("want", ""))
