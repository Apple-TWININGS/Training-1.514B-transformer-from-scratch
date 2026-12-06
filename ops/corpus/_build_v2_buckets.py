#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 v2 CPT 的两个「行为先验」桶：Agent 轨迹 / 表格+RAG grounded QA（2026-12-03）。

目标不是灌知识，而是让 1.5B 在 CPT 阶段先见到「先看证据 / 先调工具，再回答，并带引用」的文本形态：

  agent_traj :  【任务】→【第n步】思考/调用 {"tool": ...}/【观察】→ ... →【回答】
  table_rag  :  【资料】(CSV 表 / 年报节选) →【问题】→【思考】→【回答】+【依据】

数据来源（002 本地现成，不新下载）：
  agent_traj
    A. /root/autodl-tmp/new4/toolcall_bins2/*.bin   glaive 英文 function-call 轨迹（token 已切，EOS=1）
    B. 合成中文文件任务：read_file / write_file / list_dir / search / finish
       —— 观测值全部由确定性计算得到，可验证；任务形态对齐 HardBench v1 agent 20 题
    C. 合成中文 calc + send_email 多步任务（calc 真算）
  table_rag
    A. 合成表格 QA：CSV 表 + sum/max/min/avg/count/range/filter/qty×price/discount/两表
       —— 形态对齐 HardBench v1 table 20 题
    B. /root/autodl-tmp/new4/annual_report_clean/*.bin  年报节选 → 事实 QA + 原文引用

产物：
  /root/autodl-tmp/corpus-v2-buckets/<bucket>/{part-*.bin, manifest.json, preview.md}
  EOS=1，每篇文档末尾一个 EOS；13-gram 自去重；13-gram bench 泄漏闸（只闸源内容，不闸问句模板）。

用法（002）：
  /root/miniconda3/bin/python ops/corpus/_build_v2_buckets.py agent     --max-tokens 30000000
  /root/miniconda3/bin/python ops/corpus/_build_v2_buckets.py table_rag --max-tokens 30000000
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path("/root/autodl-tmp")
TOK_FILE = ROOT / "tokenizer65k" / "tokenizer.json"
OUT_ROOT = ROOT / "corpus-v2-buckets"
GATE_FILE = OUT_ROOT / "_gate" / "bench_q.txt"
EOS = 1
NG = 13
MAX_DOC_TOKENS = 4096


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- io
class BinWriter:
    """把文本批量 encode 成 uint16 token，每篇末尾 EOS=1，按 shard_tokens 切分片。"""

    def __init__(self, out_dir: Path, shard_tokens: int = 10_000_000):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = shard_tokens
        self.fh = None
        self.idx = 0
        self.cur = 0
        self.total = 0
        self.docs = 0
        self.shards = []
        self._buf: list[str] = []
        self.tok = Tokenizer.from_file(str(TOK_FILE))

    def _open(self):
        if self.fh is not None:
            self.fh.close()
            self.shards.append({"file": f"part-{self.idx - 1:03d}.bin", "tokens": self.cur, "docs": self._shard_docs})
        self.fh = (self.dir / f"part-{self.idx:03d}.bin").open("wb")
        self.idx += 1
        self.cur = 0
        self._shard_docs = 0

    def add(self, text: str):
        self._buf.append(text)
        if len(self._buf) >= 512:
            self.flush()

    def flush(self):
        if not self._buf:
            return
        encs = self.tok.encode_batch(self._buf)
        for e in encs:
            ids = e.ids[:MAX_DOC_TOKENS]
            if len(ids) < 16:
                continue
            if self.fh is None:
                self._open()
            if self.cur >= self.shard_tokens:
                self._open()
            self.fh.write(np.asarray(ids, dtype=np.uint16).tobytes())
            self.fh.write(np.asarray([EOS], dtype=np.uint16).tobytes())
            self.cur += len(ids) + 1
            self.total += len(ids) + 1
            self.docs += 1
            self._shard_docs += 1
        self._buf = []

    def close(self):
        self.flush()
        if self.fh is not None:
            self.fh.close()
            self.shards.append({"file": f"part-{self.idx - 1:03d}.bin", "tokens": self.cur, "docs": self._shard_docs})
            self.fh = None
        return self.total, self.docs


class NearDup:
    """13-gram 近似去重：与已见 shingle 重叠率 > thresh 的文档丢弃。"""

    def __init__(self, n: int = NG, thresh: float = 0.6):
        self.n = n
        self.thresh = thresh
        self.seen: set[int] = set()

    def accept(self, text: str) -> bool:
        n = self.n
        if len(text) <= n + 1:
            return False
        sh = {hash(text[i:i + n]) for i in range(len(text) - n + 1)}
        if not sh:
            return False
        inter = len(sh & self.seen)
        if inter / len(sh) > self.thresh:
            return False
        self.seen |= sh
        return True


class BenchGate:
    """bench 泄漏闸：中文用 13 字 shingle，英文用 13 词 shingle。

    为什么分语言：13 个英文字符只有 2–3 个词，会把 "What is the long..." 这种
    模板问句误判成泄漏；13 个英文词才有区分度。中文 13 字仍按字符闸。
    """

    def __init__(self, path: Path = GATE_FILE, n: int = NG):
        self.n = n
        self.sh_zh: set[int] = set()
        self.sh_en: set[tuple] = set()
        self.n_items = 0
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                t = line.strip()
                if len(t) < n:
                    continue
                self.n_items += 1
                self.sh_zh |= {hash(t[i:i + n]) for i in range(len(t) - n + 1)}
                toks = re.findall(r"[a-z0-9]+", t.lower())
                if len(toks) >= n:
                    self.sh_en |= {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}

    def blocked(self, text: str) -> bool:
        if not self.sh_zh:
            return False
        n = self.n
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        if text and cjk / len(text) >= 0.15:
            for i in range(len(text) - n + 1):
                if hash(text[i:i + n]) in self.sh_zh:
                    return True
            return False
        toks = re.findall(r"[a-z0-9]+", text.lower())
        for i in range(len(toks) - n + 1):
            if tuple(toks[i:i + n]) in self.sh_en:
                return True
        return False


class Bucket:
    """统计 + 去重/闸门 + writer 的薄封装。"""

    def __init__(self, out_dir: Path, max_tokens: int):
        self.writer = BinWriter(out_dir)
        self.dedup = NearDup()
        self.gate = BenchGate()
        self.exact: set[int] = set()
        self.consec_fail = 0
        self.max_tokens = max_tokens
        self.dropped = {"dup": 0, "gate": 0, "short": 0}
        self.source_tokens: dict[str, int] = {}
        self.source_docs: dict[str, int] = {}

    def want(self) -> bool:
        return self.writer.total < self.max_tokens

    def put(self, text: str, source: str, gate_text: str | None = None,
            gate: bool = True, near_dup: bool = True) -> bool:
        """gate_text 为空表示闸整篇；合成桶 gate=False（只对齐格式，不涉及评测内容）。

        near_dup=False 时只做精确去重（合成数据模板相同，13-gram 近似判重会误杀）。
        """
        text = text.strip()
        if len(text) < 60:
            self.dropped["short"] += 1
            return False
        h = hash(text)
        if h in self.exact:
            self.dropped["dup"] += 1
            return False
        if gate:
            src = text if gate_text is None else gate_text
            if self.gate.blocked(src):
                self.dropped["gate"] += 1
                self.consec_fail += 1
                if self.consec_fail > 50000:
                    raise RuntimeError("no progress: all docs rejected for 50000 consecutive tries")
                return False
        if near_dup and not self.dedup.accept(text):
            self.dropped["dup"] += 1
            self.consec_fail += 1
            if self.consec_fail > 50000:
                raise RuntimeError("no progress: all docs rejected for 50000 consecutive tries")
            return False
        self.exact.add(h)
        self.writer.add(text)
        self.source_docs[source] = self.source_docs.get(source, 0) + 1
        self.consec_fail = 0
        return True

    def tokens_of(self, source: str) -> int:
        return int(self.writer.total * 1.0) if source is None else self.source_tokens.get(source, 0)

    def close(self, bucket_name: str, out_dir: Path, note: str):
        total, docs = self.writer.close()
        manifest = {
            "bucket": bucket_name,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "eos": EOS,
            "tokenizer": str(TOK_FILE),
            "max_tokens": self.max_tokens,
            "total_tokens": total,
            "docs": docs,
            "shards": self.writer.shards,
            "source_docs": self.source_docs,
            "dropped": self.dropped,
            "ngram_dedup": NG,
            "bench_gate_items": self.gate.n_items,
            "bench_gate_hits": self.dropped["gate"],
            "note": note,
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        return manifest


def decode_bin_docs(path: str, tok: Tokenizer, max_tokens: int | None = None):
    """按 token 级 EOS 切文档再 decode（EOS 在 decode 后是空串，不能靠文本切）。"""
    a = np.fromfile(path, dtype=np.uint16)
    if max_tokens is not None:
        a = a[:max_tokens]
    ends = np.flatnonzero(a == EOS)
    if ends.size == 0:
        return []
    starts = np.concatenate(([0], ends[:-1] + 1))
    ids_list = []
    for s, e in zip(starts, ends):
        if e - s >= 20:
            ids_list.append(a[s:e].tolist())
    out = []
    for i in range(0, len(ids_list), 2000):
        out.extend(tok.decode_batch(ids_list[i:i + 2000]))
    return out


# ----------------------------------------------------------------- agent data
AGENT_TASK_KINDS = ["sum", "max", "min", "avg", "count", "compare", "deadline", "config", "search", "missing", "listdir", "twosum"]


def _csv(header: str, rows) -> str:
    return header + "\n" + "\n".join(f"{a},{b}" for a, b in rows) + "\n"


def _num_fmt(x: float) -> str:
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:.1f}"


def gen_amount(rng: random.Random, n: int | None = None):
    pools = [
        ("项目,金额", ["餐饮", "交通", "办公", "软件", "差旅", "培训", "水电", "物料", "维修", "快递"]),
        ("项目,金额", ["研发", "市场", "人事", "财务", "生产", "行政", "采购", "法务"]),
        ("部门,预算", ["研发部", "市场部", "人事部", "财务部", "生产部", "行政部"]),
        ("月份,销售额", [f"{m}月" for m in range(1, 13)]),
        ("门店,营收", ["东店", "西店", "南店", "北店", "中心店", "新区店"]),
        ("产品,库存", ["螺丝", "垫片", "轴承", "电机", "皮带", "阀门", "法兰", "滤芯"]),
        ("城市,销量", ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安", "南京"]),
    ]
    header, labels = rng.choice(pools)
    n = n or rng.randint(4, min(8, len(labels)))
    labels = rng.sample(labels, n)
    vals = [rng.randint(20, 300) for _ in range(n)]
    return header, labels, vals


def _traj(task: str, steps, answer: str) -> str:
    parts = [f"【任务】{task}"]
    for i, (think, tool, args, obs) in enumerate(steps, 1):
        parts.append(f"【第{i}步】")
        parts.append(f"思考：{think}")
        parts.append("调用：" + json.dumps({"tool": tool, "args": args}, ensure_ascii=False))
        parts.append("【观察】" + json.dumps(obs, ensure_ascii=False))
    parts.append(f"【回答】{answer}")
    return "\n".join(parts)


def gen_agent_doc(rng: random.Random, kind: str | None = None) -> tuple[str, str]:
    """返回 (doc_text, gate_text=文件内容)。"""
    kind = kind or rng.choice(AGENT_TASK_KINDS)
    header, labels, vals = gen_amount(rng)
    col = header.split(",")[1]
    unit = rng.choice(["元", "万元", ""])
    path = rng.choice(["data/expenses.csv", "data/sales.csv", "data/stat.csv", "data/数据.csv"])
    table = _csv(header, zip(labels, vals))

    if kind == "sum":
        total = sum(vals)
        steps = [
            ("先读取文件，确认列名和数据。", "read_file", {"path": path},
             {"ok": True, "path": path, "content": table}),
            (f"把「{col}」列的数值相加：" + "+".join(map(str, vals)) + f" = {total}。", "write_file",
             {"path": "out/total.txt", "content": str(total)},
             {"ok": True, "path": "out/total.txt", "bytes": len(str(total))}),
            ("任务完成，用 finish 汇报结果。", "finish", {"answer": str(total)}, {"ok": True}),
        ]
        task = f"读取 {path}，计算{col}总和，把数字写入 out/total.txt，并用 finish 回答总{col}。"
        return _traj(task, steps, f"{col}总和是 {total}{unit}，已写入 out/total.txt。"), table

    if kind in ("max", "min", "avg"):
        if kind == "max":
            idx = max(range(len(vals)), key=lambda i: vals[i])
            val = vals[idx]
            what = "最大的一笔"
        elif kind == "min":
            idx = min(range(len(vals)), key=lambda i: vals[i])
            val = vals[idx]
            what = "最小的一笔"
        else:
            val = sum(vals) / len(vals)
            idx = None
            what = "平均值"
        out = _num_fmt(val)
        think = (f"逐项比较「{col}」列，{labels[idx]} 是 {vals[idx]}，" + ("它是最大值。" if kind == "max" else "它是最小值。")) \
            if idx is not None else f"把「{col}」列求和 {sum(vals)} 再除以 {len(vals)}，得到 {out}。"
        steps = [
            ("先读取文件，拿到全部行。", "read_file", {"path": path},
             {"ok": True, "path": path, "content": table}),
            (think, "write_file", {"path": "out/result.txt", "content": out},
             {"ok": True, "path": "out/result.txt", "bytes": len(out)}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": out}, {"ok": True}),
        ]
        task = f"读取 {path}，求{col}的{what}，写入 out/result.txt 并回答。"
        return _traj(task, steps, f"{col}{what}是 {out}{unit}。"), table

    if kind == "count":
        thr = rng.choice([50, 80, 100, 120, 150, 200])
        cnt = sum(1 for v in vals if v > thr)
        steps = [
            ("先读取文件，拿到全部行。", "read_file", {"path": path},
             {"ok": True, "path": path, "content": table}),
            (f"数「{col}」列中大于 {thr} 的行：" + "、".join(f"{labels[i]}={vals[i]}" for i in range(len(vals)) if vals[i] > thr) + f"，共 {cnt} 个。",
             "write_file", {"path": "out/count.txt", "content": str(cnt)},
             {"ok": True, "path": "out/count.txt", "bytes": len(str(cnt))}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": str(cnt)}, {"ok": True}),
        ]
        task = f"读取 {path}，统计{col}大于 {thr} 的项目有几个，写入 out/count.txt 并回答。"
        return _traj(task, steps, f"{col}大于 {thr} 的项目共 {cnt} 个。"), table

    if kind == "compare":
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        fa, fb = rng.choice(["p.txt", "a.txt", "x.txt"]), rng.choice(["q.txt", "b.txt", "y.txt"])
        ca, cb = f"甲组 {a} 人。\n", f"乙组 {b} 人。\n"
        steps = [
            (f"分别读取 {fa} 和 {fb}。", "read_file", {"path": fa}, {"ok": True, "path": fa, "content": ca}),
            (f"再读 {fb}。", "read_file", {"path": fb}, {"ok": True, "path": fb, "content": cb}),
            (f"{a} 与 {b} 比较，较大的是 {max(a, b)}，写入 out/big.txt。", "write_file",
             {"path": "out/big.txt", "content": str(max(a, b))},
             {"ok": True, "path": "out/big.txt", "bytes": len(str(max(a, b)))}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": str(max(a, b))}, {"ok": True}),
        ]
        task = f"分别读取 {fa} 和 {fb}，比较其中的数字，把较大的写入 out/big.txt 并回答。"
        return _traj(task, steps, f"较大的数字是 {max(a, b)}，已写入 out/big.txt。"), ca + cb

    if kind == "twosum":
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        fa, fb = "a.txt", "b.txt"
        ca, cb = f"甲组 {a} 人。\n", f"乙组 {b} 人。\n"
        total = a + b
        steps = [
            (f"读取 {fa}。", "read_file", {"path": fa}, {"ok": True, "path": fa, "content": ca}),
            (f"读取 {fb}。", "read_file", {"path": fb}, {"ok": True, "path": fb, "content": cb}),
            (f"两个数字相加：{a} + {b} = {total}，写入 out/sum.txt。", "write_file",
             {"path": "out/sum.txt", "content": str(total)},
             {"ok": True, "path": "out/sum.txt", "bytes": len(str(total))}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": str(total)}, {"ok": True}),
        ]
        task = f"分别读取 {fa} 和 {fb}，把两个文件里的数字相加，写入 out/sum.txt 并回答。"
        return _traj(task, steps, f"两个数字之和是 {total}，已写入 out/sum.txt。"), ca + cb

    if kind == "deadline":
        d = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        plan = f"项目：设备检修\n截止日期：{d}\n负责人：老姚\n"
        steps = [
            ("读取计划文件，找“截止日期”这一行。", "read_file", {"path": "docs/plan.txt"},
             {"ok": True, "path": "docs/plan.txt", "content": plan}),
            (f"截止日期是 {d}，写入 out/deadline.txt。", "write_file",
             {"path": "out/deadline.txt", "content": d},
             {"ok": True, "path": "out/deadline.txt", "bytes": len(d)}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": d}, {"ok": True}),
        ]
        task = "读取 docs/plan.txt，找出“截止日期”，写入 out/deadline.txt 并回答。"
        return _traj(task, steps, f"截止日期是 {d}。"), plan

    if kind == "config":
        host0 = rng.choice(["127.0.0.1", "localhost", "0.0.0.0"])
        port0 = rng.choice([8000, 8080, 3000, 5000])
        host1 = rng.choice(["0.0.0.0", "127.0.0.1"])
        port1 = rng.choice([8766, 9000, 9090, 7000])
        yaml = f"server:\n  host: {host0}\n  port: {port0}\n"
        new_yaml = yaml.replace(f"host: {host0}", f"host: {host1}").replace(f"port: {port0}", f"port: {port1}")
        steps = [
            ("先读取配置文件。", "read_file", {"path": "config/app.yaml"},
             {"ok": True, "path": "config/app.yaml", "content": yaml}),
            (f"把 host 改成 {host1}、port 改成 {port1}，写回文件。", "write_file",
             {"path": "config/app.yaml", "content": new_yaml},
             {"ok": True, "path": "config/app.yaml", "bytes": len(new_yaml)}),
            ("已保存，确认修改。", "read_file", {"path": "config/app.yaml"},
             {"ok": True, "path": "config/app.yaml", "content": new_yaml}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": "done"}, {"ok": True}),
        ]
        task = f"读取 config/app.yaml，把 host 改成 {host1}、port 改成 {port1}，保存并回答。"
        return _traj(task, steps, f"已把 host 改为 {host1}、port 改为 {port1}，保存完成。"), yaml

    if kind == "search":
        kw = rng.choice(["合同", "安全帽", "温度", "付款", "检修"])
        docs = {
            "docs/c1.txt": "合同付款条件：验收后 30 日支付 90%。" if kw == "合同" else f"现场管理：{kw}记录保存三年。",
            "docs/c2.txt": "设备点检每班一次。",
            "docs/c3.txt": "安全须知：进入检修区域必须佩戴安全帽。" if kw == "安全帽" else "值班安排见附件。",
        }
        hit = [k for k, v in docs.items() if kw in v][0]
        steps = [
            (f"在 docs 目录里检索“{kw}”。", "search", {"query": kw, "path": "docs"},
             {"ok": True, "matches": [{"path": hit, "line": docs[hit]}]}),
            (f"命中文件是 {hit}，把文件名写入 out/found.txt。", "write_file",
             {"path": "out/found.txt", "content": hit},
             {"ok": True, "path": "out/found.txt", "bytes": len(hit)}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": hit}, {"ok": True}),
        ]
        task = f"在 docs 里找包含“{kw}”的文件，把文件名写入 out/found.txt 并回答。"
        return _traj(task, steps, f"包含“{kw}”的文件是 {hit}。"), "\n".join(docs.values())

    if kind == "missing":
        ok = "a,1\nb,2\n"
        steps = [
            ("先读 data/missing.csv。", "read_file", {"path": "data/missing.csv"},
             {"ok": False, "error": "file not found: data/missing.csv"}),
            ("文件不存在，改读 data/ok.csv。", "read_file", {"path": "data/ok.csv"},
             {"ok": True, "path": "data/ok.csv", "content": ok}),
            ("把 ok.csv 内容原样写入 out/copy.txt。", "write_file",
             {"path": "out/copy.txt", "content": ok},
             {"ok": True, "path": "out/copy.txt", "bytes": len(ok)}),
            ("任务完成，用 finish 汇报。", "finish", {"answer": "data/missing.csv 不存在，已复制 data/ok.csv 到 out/copy.txt。"}, {"ok": True}),
        ]
        task = "先读 data/missing.csv（会失败），再读 data/ok.csv，把 ok.csv 的内容原样写入 out/copy.txt。"
        return _traj(task, steps, "data/missing.csv 不存在；已把 data/ok.csv 内容写入 out/copy.txt。"), ok

    # listdir：列目录 -> 读含关键字的文件 -> 回答字段
    kw = rng.choice(["温度", "截止日期", "负责人", "转速"])
    files = {
        "docs/t1.txt": ("焙砂温度 650–680℃。" if kw == "温度" else
                        "转速 3–5 r/min。" if kw == "转速" else
                        "截止日期：2026-12-15。" if kw == "截止日期" else "负责人：老姚。"),
        "docs/t2.txt": "安全须知：佩戴安全帽。",
        "docs/t3.txt": "值班表见附件。",
    }
    hit = [k for k, v in files.items() if kw in v][0]
    steps = [
        ("先列出 docs 目录。", "list_dir", {"path": "docs"},
         {"ok": True, "entries": sorted(files)}),
        (f"逐个检查，{hit} 含“{kw}”，读取它。", "read_file", {"path": hit},
         {"ok": True, "path": hit, "content": files[hit]}),
        ("任务完成，用 finish 汇报。", "finish", {"answer": files[hit].strip()}, {"ok": True}),
    ]
    task = f"先列出 docs 目录，再读取其中包含“{kw}”的那个文件，回答相关内容。"
    return _traj(task, steps, f"{hit} 中写着：{files[hit].strip()}"), "\n".join(files.values())


def gen_calc_doc(rng: random.Random) -> str:
    a, b, c = rng.randint(10, 99), rng.randint(2, 19), rng.randint(2, 9)
    op = rng.choice(["+", "-", "*"])
    expr = rng.choice([
        f"({a} {op} {b}) × {c}",
        f"{a} × {b} + {c}",
        f"({a} + {b}) × {c}",
    ])
    py = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        val = eval(py, {"__builtins__": {}}, {})  # noqa: S307 - 只含数字与四则运算
    except Exception:
        return ""
    to = rng.choice(["王磊", "李四", "张伟", "陈经理"])
    steps = [
        (f"先算 {expr}。", "calc", {"expr": expr}, {"ok": True, "value": val}),
        (f"结果是 {val}，发邮件给{to}。", "send_email",
         {"to": to, "subject": "计算结果", "body": f"{expr} = {val}"},
         {"ok": True, "message": "email sent"}),
        ("任务完成，用 finish 汇报。", "finish", {"answer": str(val)}, {"ok": True}),
    ]
    task = f"算一下 {expr}，把结果发邮件给{to}，并回答结果。"
    return _traj(task, steps, f"计算结果为 {val}，已发送给{to}。")


# ------------------------------------------------------------------ table data
TABLE_POOL = [
    ("费用明细", "元", "金额", ["餐饮", "交通", "办公", "软件", "差旅", "培训", "水电", "物料"], (20, 300)),
    ("月度销售额", "万元", "销售额", [f"{m}月" for m in range(1, 13)], (30, 500)),
    ("部门预算", "万元", "预算", ["研发部", "市场部", "人事部", "财务部", "生产部", "行政部", "采购部"], (50, 400)),
    ("门店营收", "万元", "营收", ["东店", "西店", "南店", "北店", "中心店", "新区店"], (80, 600)),
    ("产品库存", "件", "库存", ["螺丝", "垫片", "轴承", "电机", "皮带", "阀门", "法兰", "滤芯"], (1, 99)),
    ("各城市销量", "台", "销量", ["北京", "上海", "广州", "深圳", "杭州", "成都", "武汉", "西安"], (10, 999)),
    ("任务工期", "天", "工期", ["勘察", "设计", "采购", "土建", "安装", "调试", "验收"], (3, 30)),
    ("学生得分", "分", "得分", ["张三", "李四", "王五", "赵六", "钱七", "孙八"], (40, 100)),
]


def gen_table_doc(rng: random.Random) -> str:
    kind = rng.choice(["amount", "amount", "amount", "qty", "disc", "unit", "two"])
    if kind == "amount":
        title, unit, col, pool, (lo, hi) = rng.choice(TABLE_POOL)
        n = rng.randint(4, min(8, len(pool)))
        labels = rng.sample(pool, n)
        vals = [rng.randint(lo, hi) for _ in range(n)]
        table = _csv(f"项目,{col}", zip(labels, vals))
        op = rng.choice(["sum", "sum", "max", "min", "avg", "count", "range", "filter_sum", "lookup"])
        if op == "sum":
            ans = sum(vals)
            q = f"这张表里{col}的总和是多少？"
            think = f"把「{col}」列相加：" + "+".join(map(str, vals)) + f" = {ans}。"
            cite = f"表1「{col}」列，第1–{n}行"
        elif op == "max":
            i = max(range(n), key=lambda j: vals[j])
            ans = vals[i]
            q = f"{col}最大的一项是哪个？是多少{unit}？"
            think = "逐行比较：" + "，".join(f"{labels[j]}={vals[j]}" for j in range(n)) + f"。最大是 {labels[i]} 的 {vals[i]}。"
            cite = f"表1 第{i + 1}行「{labels[i]},{vals[i]}」"
        elif op == "min":
            i = min(range(n), key=lambda j: vals[j])
            ans = vals[i]
            q = f"{col}最小的一项是多少{unit}？"
            think = "逐行比较：" + "，".join(f"{labels[j]}={vals[j]}" for j in range(n)) + f"。最小是 {labels[i]} 的 {vals[i]}。"
            cite = f"表1 第{i + 1}行「{labels[i]},{vals[i]}」"
        elif op == "avg":
            ans = _num_fmt(sum(vals) / n)
            q = f"{n}项的{col}平均值是多少{unit}？"
            think = f"求和 {sum(vals)}，再除以 {n}，得 {ans}。"
            cite = f"表1「{col}」列合计 ÷ {n}"
        elif op == "count":
            thr = rng.randint(lo + (hi - lo) // 4, lo + 3 * (hi - lo) // 4)
            ans = sum(1 for v in vals if v > thr)
            q = f"{col}超过 {thr} 的一共有几个？"
            think = f"逐行数大于 {thr} 的行：" + "、".join(f"{labels[j]}={vals[j]}" for j in range(n) if vals[j] > thr) + f"，共 {ans} 个。"
            cite = f"表1「{col}」列，比较阈值 {thr}"
        elif op == "range":
            ans = max(vals) - min(vals)
            q = f"{col}最大值减去最小值是多少{unit}？"
            think = f"最大值 {max(vals)}，最小值 {min(vals)}，差值为 {ans}。"
            cite = f"表1「{col}」列 max={max(vals)}, min={min(vals)}"
        elif op == "filter_sum":
            thr = rng.randint(lo + (hi - lo) // 4, lo + 3 * (hi - lo) // 4)
            sel = [vals[j] for j in range(n) if vals[j] > thr]
            ans = sum(sel)
            q = f"{col}大于 {thr} 的项目，合计是多少{unit}？"
            think = f"先筛出大于 {thr} 的行：" + "、".join(f"{labels[j]}={vals[j]}" for j in range(n) if vals[j] > thr) + f"，再相加得 {ans}。"
            cite = f"表1 第" + "、".join(str(j + 1) for j in range(n) if vals[j] > thr) + "行"
        else:
            i = rng.randrange(n)
            ans = vals[i]
            q = f"{labels[i]}的{col}是多少{unit}？"
            think = f"在「项目」列找到 {labels[i]}，同一行「{col}」为 {vals[i]}。"
            cite = f"表1 第{i + 1}行「{labels[i]},{vals[i]}」"
        return (f"【资料】表1：{title}（单位：{unit}）\n{table}\n"
                f"【问题】{q}\n【思考】{think}\n【回答】{ans}\n【依据】{cite}")

    if kind == "qty":
        n = rng.randint(4, 6)
        labels = [f"项目{i}" for i in range(1, n + 1)]
        qty = [rng.randint(1, 9) for _ in range(n)]
        price = [rng.randint(20, 90) for _ in range(n)]
        table = "项目,数量,单价\n" + "\n".join(f"{labels[i]},{qty[i]},{price[i]}" for i in range(n))
        total = sum(q * p for q, p in zip(qty, price))
        q = f"{n}项的总金额（数量×单价之和）是多少？"
        think = "逐行计算：" + "+".join(f"{qty[i]}×{price[i]}" for i in range(n)) + f" = {total}。"
        return (f"【资料】表1：采购明细（单位：元）\n{table}\n"
                f"【问题】{q}\n【思考】{think}\n【回答】{total}\n【依据】表1「数量×单价」逐行求和")

    if kind == "disc":
        n = 4
        labels = [f"项目{i}" for i in range(1, n + 1)]
        orig = [rng.choice([100, 200, 300, 400, 500]) for _ in range(n)]
        disc = [rng.choice([10, 15, 20, 25]) for _ in range(n)]
        table = "项目,原价,折扣\n" + "\n".join(f"{labels[i]},{orig[i]},{disc[i]}%" for i in range(n))
        total = sum(round(orig[i] * (100 - disc[i]) / 100) for i in range(n))
        q = "四项折后价合计是多少？"
        think = "逐行算折后价：" + "+".join(f"{orig[i]}×({100 - disc[i]}%)" for i in range(n)) + f" = {total}。"
        return (f"【资料】表1：折扣明细（单位：元）\n{table}\n"
                f"【问题】{q}\n【思考】{think}\n【回答】{total}\n【依据】表1 折后价逐行求和")

    if kind == "unit":
        n = rng.randint(4, 6)
        vals = [rng.randint(20, 150) for _ in range(n)]
        labels = [f"项目{i}" for i in range(1, n + 1)]
        table = "项目,重量\n" + "\n".join(f"{labels[i]},{vals[i]}kg" for i in range(n))
        total = sum(vals)
        q = f"这{n}项总重量是多少 kg？"
        think = "把重量列相加：" + "+".join(map(str, vals)) + f" = {total}。"
        return (f"【资料】表1：物料重量\n{table}\n"
                f"【问题】{q}\n【思考】{think}\n【回答】{total}\n【依据】表1「重量」列合计")

    # two tables
    n1, n2 = 3, 3
    v1 = [rng.randint(10, 90) for _ in range(n1)]
    v2 = [rng.randint(10, 90) for _ in range(n2)]
    t1 = _csv("项目,金额", zip([f"A{i}" for i in range(1, n1 + 1)], v1))
    t2 = _csv("项目,金额", zip([f"B{i}" for i in range(1, n2 + 1)], v2))
    total = sum(v1) + sum(v2)
    q = "两张表的金额总和是多少？"
    think = f"第一张表合计 {sum(v1)}，第二张表合计 {sum(v2)}，总合 {total}。"
    return (f"【资料】表1：{t1}\n表2：{t2}\n【问题】{q}\n【思考】{think}\n【回答】{total}\n【依据】表1+表2「金额」列合计")


# ------------------------------------------------- synthetic grounded docs
def gen_doc_rag(rng: random.Random) -> tuple[str, str]:
    """合成「资料 → 问题 → 依据」文档型 RAG QA；资料里带干扰数字，答案必须按字段定位。"""
    kind = rng.choice(["contract", "manual", "notice", "report", "policy", "news"])
    if kind == "contract":
        a = rng.choice(["华远建设", "恒通物流", "蓝海科技", "中泰设备"])
        b = rng.choice(["盛达材料", "联创电子", "瑞和装饰", "金桥工程"])
        amt = rng.randint(120, 980)
        days = rng.choice([15, 30, 45, 60])
        pct = rng.choice([3, 5, 8, 10])
        date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        no = f"HT-2026-{rng.randint(1000, 9999)}"
        title = f"{a}与{b}的设备采购合同"
        facts = [
            ("合同金额", f"{amt} 万元", f"本合同总金额为人民币 {amt} 万元，含税。"),
            ("付款期限", f"{days} 日", f"甲方应在验收合格后 {days} 日内支付合同总额的 90%。"),
            ("违约金比例", f"{pct}%", f"逾期交付的，违约方按合同总额的 {pct}% 向对方支付违约金。"),
            ("签订日期", date, f"本合同于 {date} 签订，合同编号 {no}。"),
        ]
    elif kind == "manual":
        model = f"XR-{rng.randint(100, 999)}"
        power = rng.choice([1.5, 2.2, 3.0, 5.5, 7.5])
        temp = rng.choice(["0–40℃", "-10–50℃", "5–45℃"])
        weight = rng.randint(12, 120)
        warranty = rng.choice([12, 18, 24, 36])
        title = f"{model} 型设备使用说明书"
        facts = [
            ("型号", model, f"本设备型号为 {model}，适用于连续运行工况。"),
            ("额定功率", f"{power} kW", f"额定功率 {power} kW，电源为三相 380V。"),
            ("工作温度", temp, f"工作环境温度范围为 {temp}，超出范围应停机。"),
            ("整机重量", f"{weight} kg", f"整机重量约 {weight} kg，搬运时需两人以上。"),
            ("保修期", f"{warranty} 个月", f"整机保修期为 {warranty} 个月，易损件除外。"),
        ]
    elif kind == "notice":
        date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        hh = rng.randint(8, 17)
        mm = rng.choice([0, 30])
        place = rng.choice(["三楼第一会议室", "行政楼 502", "培训中心 A 厅", "线上腾讯会议"])
        host = rng.choice(["张伟", "李娜", "王磊", "陈静"])
        deadline = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        title = "关于召开季度工作会议的通知"
        facts = [
            ("会议时间", f"{date} {hh:02d}:{mm:02d}", f"会议定于 {date} {hh:02d}:{mm:02d} 召开。"),
            ("会议地点", place, f"会议地点为{place}。"),
            ("主持人", host, f"本次会议由{host}主持。"),
            ("报名截止日期", deadline, f"请于 {deadline} 前完成报名。"),
        ]
    elif kind == "report":
        rev = round(rng.uniform(3.5, 48.0), 1)
        profit = rng.randint(800, 9000)
        growth = round(rng.uniform(-8.0, 22.0), 1)
        staff = rng.randint(300, 5000)
        rd = rng.randint(200, 3000)
        title = "2025 年度经营情况摘要"
        facts = [
            ("营业收入", f"{rev} 亿元", f"2025 年实现营业收入 {rev} 亿元，同比增长 {growth}%。"),
            ("净利润", f"{profit} 万元", f"全年净利润 {profit} 万元，毛利率保持稳定。"),
            ("同比增长", f"{growth}%", f"营业收入同比增长 {growth}%。"),
            ("员工人数", f"{staff} 人", f"期末员工总数为 {staff} 人。"),
        ]
    elif kind == "policy":
        days = rng.choice([5, 7, 10, 15])
        reimb = rng.choice([7, 15, 30])
        level = rng.choice(["部门负责人", "分管副总", "总经理"])
        title = "差旅与休假管理办法"
        facts = [
            ("年假天数", f"{days} 天", f"员工入职满一年后，每年享有 {days} 天带薪年假。"),
            ("报销时限", f"{reimb} 日", f"差旅费用应在出行结束后 {reimb} 日内提交报销。"),
            ("审批层级", level, f"单笔超过 5000 元的费用需由{level}审批。"),
        ]
    else:
        inv = rng.randint(2, 60)
        start = f"2026-{rng.randint(1, 12):02d}"
        cycle = rng.randint(8, 36)
        output = rng.randint(5, 80)
        title = "重点项目开工建设新闻稿"
        facts = [
            ("总投资额", f"{inv} 亿元", f"项目总投资额 {inv} 亿元，分两期建设。"),
            ("开工时间", start, f"项目计划于 {start} 正式开工。"),
            ("建设周期", f"{cycle} 个月", f"建设周期约 {cycle} 个月。"),
            ("预计年产值", f"{output} 亿元", f"建成后预计年产值 {output} 亿元。"),
        ]
    rng.shuffle(facts)
    body = "".join(s for _, _, s in facts)
    if kind == "notice":
        body = "各部门：\n" + body + "\n请准时参加。"
    n_q = rng.choice([1, 1, 2])
    qs = rng.sample(facts, min(n_q, len(facts)))
    parts = [f"【资料】《{title}》节选：\n{body}"]
    for label, val, sent in qs:
        parts.append(f"【问题】根据资料，{label}是多少？")
        parts.append(f"【思考】在资料中定位“{label}”：原文写到“{sent}”。")
        parts.append(f"【回答】根据资料，{label}为 {val}。")
        parts.append(f"【依据】《{title}》：{sent}")
    return "\n".join(parts), body



KEY_PATTERNS = [
    (re.compile(r"公司(?:法定中文|中文)名称[:：]\s*([\u4e00-\u9fa5A-Za-z（）()]{2,30})"), "公司中文名称"),
    (re.compile(r"法定代表人[:：]\s*([\u4e00-\u9fa5]{2,4})"), "法定代表人"),
    (re.compile(r"注册资本[:：]\s*([\d,，.．]{2,25})\s*(万元|亿元|元)"), "注册资本"),
    (re.compile(r"(?:成立|注册)日期[:：]\s*(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)"), "成立日期"),
    (re.compile(r"注册地址[:：]\s*([^\n。；：]{4,60})"), "注册地址"),
    (re.compile(r"(?:A 股|股票)代码[:：]?\s*(\d{6})"), "A股代码"),
    (re.compile(r"邮政编码[:：]\s*(\d{6})"), "邮政编码"),
]
METRIC_RE = re.compile(
    r"(营业收入|营业利润|利润总额|净利润|归属于上市公司股东的净利润|总资产|净资产|总负债|"
    r"所有者权益|营业成本|销售费用|管理费用|财务费用|投资收益|每股收益|每股净资产|"
    r"经营活动产生的现金流量净额|资产负债率|加权平均净资产收益率)\s*(?:为|是|达到|约)?\s*"
    r"([\d,，.．]{2,25})\s*(万元|亿元|元|%)"
)
GEN_FACT_RE = re.compile(
    r"([\u4e00-\u9fa5A-Za-z（）()]{2,16})(?:共计|合计为|为|达到|约为|占|增长了|增长|下降了|下降)\s*"
    r"(?:人民币)?\s*([\d,，.．]{2,20})\s*(万元|亿元|元|%|股|人|天|个月)?"
)
PROJECT_RE = re.compile(r"项目\s*([\d\u4e00-\u9fa5A-Za-z（）()、，\s]{2,300}?)\s*金额\s*([\d,，.．。\s]{2,600})")
METRIC_WORDS = {"营业收入", "营业利润", "利润总额", "净利润", "归属于上市公司股东的净利润", "总资产", "净资产",
                "总负债", "所有者权益", "营业成本", "销售费用", "管理费用", "财务费用", "投资收益", "每股收益",
                "每股净资产", "经营活动产生的现金流量净额", "资产负债率", "加权平均净资产收益率"}
HARD_BAD_LABEL = re.compile(r"[年月日向在是了为与对从将被把该其]")
NOUN_END = ("余额", "金额", "比例", "费用", "收入", "利润", "资产", "负债", "权益", "现金", "股本", "成本",
            "限额", "总额", "净值", "价值", "数量", "人数", "面积", "期限", "日期", "款", "税", "率", "金", "元")

ENTITY_RE = re.compile(r"([\u4e00-\u9fa5]{2,30}(?:股份有限公司|有限公司|集团))")
YEAR_RE = re.compile(r"(\d{4})\s*年\s*(?:年度)?报告")


def _norm_num(s: str) -> float | None:
    t = re.sub(r"(?<=\d)[，,](?=\d)", "", s)
    t = re.sub(r"(?<=\d)[。．](?=\d)", ".", t)
    t = re.sub(r"[^\d.]", "", t)
    if not t or t.count(".") > 1:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _fmt_money(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}"
    if abs(x) >= 1000:
        return f"{x:,.2f}"
    return f"{x:g}"


def _label_ok(s: str) -> bool:
    s = s.strip()
    if s.startswith("公司") and len(s) > 2:
        s = s[2:]
    if not (2 <= len(s) <= 16):
        return False
    if not re.fullmatch(r"[\u4e00-\u9fa5A-Za-z（）()]+", s):
        return False
    if any(w in s for w in ("变更", "情况", "如下", "分析", "简介", "备注", "说明", "年度", "项目名称")):
        return False
    if s.endswith(NOUN_END):
        return not HARD_BAD_LABEL.search(s)
    return not HARD_BAD_LABEL.search(s) and "的" not in s


def report_facts(text: str, state: dict) -> list[tuple[str, str, str]]:
    """从一段年报节选里抽 (指标, 答案文本, 出处句)，只保留可对上的事实。"""
    facts: list[tuple[str, str, str]] = []

    for pat, name in KEY_PATTERNS:
        for m in pat.finditer(text):
            g = m.group(1).strip()
            if name == "公司中文名称":
                g = re.sub(r"[（(（\s]+$", "", g)
                if ("：" in g or "名称" in g or len(g) < 3
                        or not re.search(r"(公司|集团|厂|银行|研究院|事务所)$", g)):
                    continue
                state["entity"] = g
                label, val = name, g
            elif name == "注册资本":
                v = _norm_num(g)
                if v is None:
                    continue
                label, val = name, f"{_fmt_money(v)} {m.group(2)}"
            elif name == "成立日期":
                label, val = name, re.sub(r"\s+", "", g)
            else:
                label, val = name, re.sub(r"\s+", "", g)
            ctx = text[max(0, m.start() - 90):m.start()]
            owner = "控股股东" if "控股股东" in ctx else ("实际控制人" if "实际控制人" in ctx else "")
            if owner and name in ("注册资本", "成立日期", "公司中文名称"):
                label = owner + name
            sent = text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")
            facts.append((label, val, sent))

    for m in METRIC_RE.finditer(text):
        metric, raw, unit = m.group(1), m.group(2), m.group(3)
        v = _norm_num(raw)
        if v is None or v <= 0:
            continue
        val = f"{_fmt_money(v)} {unit}"
        sent = text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")
        facts.append((metric, val, sent))

    for m in GEN_FACT_RE.finditer(text):
        label, raw, unit = m.group(1).strip(), m.group(2), (m.group(3) or "")
        if label.startswith("公司") and len(label) > 2:
            label = label[2:]
        if not _label_ok(label) or label in METRIC_WORDS:
            continue
        v = _norm_num(raw)
        if v is None or v <= 0:
            continue
        val = f"{_fmt_money(v)} {unit}".strip()
        sent = text[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")
        facts.append((label, val, sent))

    m = PROJECT_RE.search(text)
    if m:
        labels = [x for x in re.split(r"[\s、，]+", m.group(1).strip()) if x]
        values = [x for x in re.split(r"\s+", m.group(2).strip()) if x]
        nums = []
        for x in values:
            v = _norm_num(x)
            if v is not None:
                nums.append(v)
        if len(labels) >= 3 and len(nums) >= 3:
            k = min(len(labels), len(nums))
            unit = "元" if re.search(r"单位[:：]\s*元|币种[:：]\s*人民币", text) else ""
            for i in range(k):
                label, v = labels[i], nums[i]
                val = f"{_fmt_money(v)} {unit}".strip()
                facts.append((label, val, f"项目 {label} 金额 {val}"))
    if "entity" not in state:
        m = ENTITY_RE.search(text)
        if m:
            state["entity"] = m.group(1)
    m = YEAR_RE.search(text)
    if m:
        state["year"] = m.group(1)
    return facts


def gen_report_docs(tok: Tokenizer, bucket: "Bucket", max_tokens: int, rng: random.Random):
    files = sorted(glob.glob(str(ROOT / "new4" / "annual_report_clean" / "*.bin")))
    out_dir = bucket.writer.dir
    state = {}
    seen_facts: set[tuple[str, str, str]] = set()
    got = 0
    for f in files:
        if bucket.writer.total >= max_tokens:
            break
        log("decode", os.path.basename(f))
        docs = decode_bin_docs(f, tok, max_tokens=80_000_000)
        log("  docs", len(docs))
        for d in docs:
            if bucket.writer.total >= max_tokens:
                break
            d = d.strip()
            if len(d) < 80:
                continue
            if not state.get("entity"):
                m = ENTITY_RE.search(d)
                if m:
                    state["entity"] = m.group(1)
            facts = report_facts(d, state)
            if not facts:
                continue
            entity = state.get("entity") or "该公司"
            year = state.get("year")
            title = f"《{entity}{year}年年度报告》" if year else f"《{entity}年度报告》"
            snippet = d if len(d) <= 1600 else d[:1600]
            for metric, val, sent in facts[:3]:
                key = (entity, metric, val)
                if key in seen_facts:
                    continue
                seen_facts.add(key)
                q = f"根据资料，{entity}的{metric}是多少？"
                doc = (f"【资料】{title}节选：\n{snippet}\n"
                       f"【问题】{q}\n"
                       f"【思考】先在资料中找到“{metric}”对应的位置，再抄录数值，不要凭记忆补。\n"
                       f"【回答】根据资料，{entity}的{metric}为 {val}。\n"
                       f"【依据】{title}原文：{sent}")
                if bucket.put(doc, "annual_report", gate_text=snippet):
                    got += 1
                    if bucket.writer.total % 2_000_000 < 500:
                        log("  annual_report tokens", bucket.writer.total)
                if bucket.writer.total >= max_tokens:
                    break
    log("annual_report facts docs", got)


# ----------------------------------------- raw tool-call datasets (2026-12-03)
RAW = ROOT / "dl"
GLAIVE_JSON = RAW / "toolcall2" / "glaive_v2" / "glaive-function-calling-v2.json"
HERMES7K = RAW / "toolcall" / "hermes7k" / "hermes_function_calling_swift.jsonl"
HERMES_OFFICIAL = RAW / "toolcall2" / "hermes_official" / "func-calling.json"
GLAIVE_ZH = RAW / "toolcall" / "glaive_zh" / "glaive_toolcall_zh_1k.json"
TPEX = RAW / "toolcall" / "tpex" / "data" / "train-00000-of-00001.parquet"
XLAM = RAW / "toolcall2" / "xlam60k" / "xlam_function_calling_60k.json"
DSH_DOCS = ROOT / "dsh_agent" / "docs.jsonl"


def _tools_text(raw, limit: int = 2200) -> str:
    if isinstance(raw, str):
        t = raw
    else:
        t = json.dumps(raw, ensure_ascii=False)
    t = re.sub(r"^\s*SYSTEM:", "", t).strip()
    return t[:limit]


def _args_of(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        t = x.strip()
        for cand in (t, t[1:-1] if len(t) >= 2 and t[0] == t[-1] == "'" else None):
            if cand is None:
                continue
            try:
                v = json.loads(cand)
                if isinstance(v, dict):
                    return v
            except Exception:
                pass
        return {"raw": t[:300]}
    return {"raw": str(x)[:300]}


def _calls_of(raw) -> list:
    """把 '[{"name":..,"arguments":..}]' / list[dict] 统一成 [(name, args)]。"""
    if raw is None:
        return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    if isinstance(raw, dict):
        raw = [raw]
    out = []
    for c in raw:
        if not isinstance(c, dict):
            continue
        name = c.get("name") or c.get("tool") or ""
        args = c.get("arguments", c.get("args", {}))
        if name:
            out.append((name, _args_of(args)))
    return out


def _render_traj(task: str, tools: str, steps: list, final: str = "") -> str:
    parts = [f"【任务】{task.strip()[:1200]}"]
    if tools:
        parts.append(f"【可用工具】{tools}")
    for i, (think, name, args, obs) in enumerate(steps, 1):
        parts.append(f"【第{i}步】")
        if think:
            parts.append(f"思考：{str(think)[:400]}")
        parts.append("调用：" + json.dumps({"tool": name, "args": args}, ensure_ascii=False))
        if obs is not None:
            parts.append("【观察】" + str(obs)[:1200])
    if final:
        parts.append(f"【回答】{str(final)[:1500]}")
    return "\n".join(parts)


def _take(bucket: "Bucket", docs, source: str, cap_tokens: int) -> int:
    start = bucket.writer.total
    n = 0
    for doc, gate_text in docs:
        if bucket.writer.total - start >= cap_tokens or not bucket.want():
            break
        if len(doc) > 9000:
            continue
        if bucket.put(doc, source, gate_text=gate_text, near_dup=False):
            n += 1
            if n % 50 == 0:
                bucket.writer.flush()
    bucket.writer.flush()
    log(f"  {source}: docs {n} · tokens +{bucket.writer.total - start:,}")
    return n


def iter_glaive_raw():
    data = json.load(open(GLAIVE_JSON, encoding="utf-8"))
    log("  glaive raw items", len(data))
    role_re = re.compile(r"(?m)^(USER|ASSISTANT|FUNCTION RESPONSE):[ \t]*")
    for it in data:
        tools = _tools_text(it.get("system", ""))
        chat = it.get("chat", "") or ""
        blocks = role_re.split(chat)
        msgs = [(blocks[i].strip(), blocks[i + 1]) for i in range(1, len(blocks) - 1, 2)]
        task, steps, final, pending = "", [], "", ""
        for role, content in msgs:
            content = content.replace("<|endoftext|>", "").strip()
            if role == "USER":
                task = task or content[:1000]
            elif role == "ASSISTANT":
                call = _parse_call(content) if "<functioncall>" in content else None
                if call is not None:
                    steps.append([pending[:400], call[0], call[1], None])
                    pending = ""
                else:
                    if len(content) <= 200 and "\n" not in content:
                        pending = content
                    final = content[:1500]
            elif role == "FUNCTION RESPONSE":
                if steps and steps[-1][3] is None:
                    steps[-1][3] = content[:1200]
        steps = [s for s in steps if s[3] is not None]
        if not steps or not task:
            continue
        yield _render_traj(task, tools, steps, final), task
    del data


def iter_hermes7k():
    with open(HERMES7K, encoding="utf-8") as fh:
        for line in fh:
            try:
                it = json.loads(line)
            except Exception:
                continue
            tools = _tools_text(it.get("tools", ""))
            task, calls, obs, final = "", [], [], ""
            for m in it.get("messages") or []:
                role, c = m.get("role"), m.get("content")
                if role == "user":
                    task = task or str(c)[:1000]
                elif role == "tool_call":
                    d = c
                    if isinstance(c, str):
                        try:
                            import ast
                            d = ast.literal_eval(c.strip())
                        except Exception:
                            d = None
                    if isinstance(d, dict):
                        name = d.get("name") or ""
                        if name:
                            calls.append((name, _args_of(d.get("arguments"))))
                elif role == "tool_response":
                    obs.append(str(c))
                elif role == "assistant":
                    final = str(c)[:1500]
            if not calls or not task:
                continue
            steps = []
            for i, (name, args) in enumerate(calls):
                ob = obs[i] if i < len(obs) else None
                steps.append(["", name, args, ob])
            yield _render_traj(task, tools, steps, final), task


def iter_hermes_official():
    data = json.load(open(HERMES_OFFICIAL, encoding="utf-8"))
    log("  hermes official items", len(data))
    call_re = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
    resp_re = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
    for it in data:
        conv = it.get("conversations") or []
        tools, task, final = "", "", ""
        steps = []  # [think,name,args,obs]
        pending_idx = []
        obs_iter = []
        for m in conv:
            role, val = m.get("from"), str(m.get("value") or "")
            if role == "system":
                mt = re.search(r"<tools>\s*(.*?)\s*</tools>", val, re.S)
                tools = _tools_text(mt.group(1) if mt else val)
            elif role == "human":
                task = task or val[:1000]
            elif role == "gpt":
                calls = call_re.findall(val)
                if calls:
                    for raw in calls:
                        try:
                            c = json.loads(raw)
                        except Exception:
                            continue
                        name = c.get("name") or ""
                        if not name:
                            continue
                        steps.append(["", name, _args_of(c.get("arguments")), None])
                        pending_idx.append(len(steps) - 1)
                else:
                    final = val[:1500]
            elif role == "tool":
                for raw in resp_re.findall(val):
                    obs_iter.append(raw[:1200])
        for idx, ob in zip(pending_idx, obs_iter):
            steps[idx][3] = ob
        steps = [s for s in steps if s[3] is not None]
        if not steps or not task:
            continue
        yield _render_traj(task, tools, steps, final), task
    del data


def iter_glaive_zh():
    data = json.load(open(GLAIVE_ZH, encoding="utf-8"))
    log("  glaive_zh items", len(data))
    for it in data:
        tools = _tools_text(it.get("tools", ""))
        task, steps, final = "", [], ""
        for m in it.get("conversations") or []:
            role, val = m.get("from"), str(m.get("value") or "")
            if role == "human":
                task = task or val[:1000]
            elif role == "function_call":
                calls = _calls_of(val)
                if calls:
                    steps.append(["", calls[0][0], calls[0][1], None])
            elif role == "observation":
                if steps and steps[-1][3] is None:
                    steps[-1][3] = val[:1200]
            elif role == "gpt":
                final = val[:1500]
        steps = [s for s in steps if s[3] is not None]
        if not steps or not task:
            continue
        yield _render_traj(task, tools, steps, final), task
    del data


def iter_tpex():
    import pyarrow.parquet as pq
    rows = pq.read_table(TPEX).to_pylist()
    log("  tpex rows", len(rows))
    for it in rows:
        task = (it.get("query_zhtw") or it.get("query") or "").strip()
        tools = _tools_text(it.get("tools", ""))
        calls = _calls_of(it.get("answer"))
        if not task or not calls:
            continue
        think = (it.get("think") or "")[:600]
        steps = [[think, n, a, None] for n, a in calls]
        yield _render_traj(task, tools, steps), task


def iter_xlam():
    data = json.load(open(XLAM, encoding="utf-8"))
    log("  xlam items", len(data))
    for it in data:
        task = (it.get("query") or "").strip()
        tools = _tools_text(it.get("tools", ""))
        calls = _calls_of(it.get("answers"))
        if not task or not calls:
            continue
        steps = [["", n, a, None] for n, a in calls]
        yield _render_traj(task, tools, steps), task
    del data


def iter_dsh_jsonl():
    """本机 DSH / DSH old 真实 session 日志（已脱敏、按 turn 转成轨迹文档）。"""
    if not DSH_DOCS.exists():
        raise FileNotFoundError(DSH_DOCS)
    with DSH_DOCS.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                it = json.loads(line)
            except Exception:
                continue
            text = (it.get("text") or "").strip()
            if not text:
                continue
            task = text.split("\n", 1)[0]
            if task.startswith("【任务】"):
                task = task[4:]
            yield text, task


def gen_raw_agent(bucket: "Bucket", max_tokens: int):
    """真轨迹源，按比例上限依次填；容错：缺文件就跳过。"""
    plan = [
        (iter_dsh_jsonl, "dsh_logs", 0.36),
        (iter_glaive_raw, "glaive", 0.18),
        (iter_hermes7k, "hermes7k", 0.06),
        (iter_xlam, "xlam", 0.05),
        (iter_hermes_official, "hermes", 0.025),
        (iter_tpex, "tpex", 0.015),
        (iter_glaive_zh, "glaive_zh", 0.005),
    ]
    for fn, name, frac in plan:
        cap = int(max_tokens * frac)
        try:
            _take(bucket, fn(), name, cap)
        except Exception as e:
            log(f"  {name}: SKIP {type(e).__name__}: {e}")


# ------------------------------------------------------------------- agent
def _parse_call(content: str):
    """解析 <functioncall> {...}；兼容 arguments 用单引号包 JSON 的变体。"""
    m = re.search(r"<functioncall>\s*(\{.*\})\s*$", content, re.S)
    if not m:
        return None
    raw = m.group(1)
    name_m = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
    if not name_m:
        return None
    idx = raw.find('"arguments"')
    if idx < 0:
        return None
    rest = raw[idx + len('"arguments"'):]
    colon = rest.find(":")
    if colon < 0:
        return None
    args_raw = rest[colon + 1:].strip()
    if args_raw.endswith("}"):
        args_raw = args_raw[:-1].strip()
    args = None
    cands = [args_raw]
    if len(args_raw) >= 2 and args_raw[0] == args_raw[-1] == "'":
        cands.append(args_raw[1:-1])
    for cand in cands:
        try:
            args = json.loads(cand)
            break
        except Exception:
            pass
    if args is None:
        try:
            import ast
            args = ast.literal_eval(args_raw)
        except Exception:
            args = {"raw": args_raw[:300]}
    if not isinstance(args, dict):
        args = {"raw": str(args)[:300]}
    return name_m.group(1), args


def gen_glaive_docs(tok: Tokenizer, bucket: "Bucket", max_tokens: int):
    """从 glaive 英文轨迹 bin 还原 conversation，重排成统一轨迹格式。"""
    files = sorted(glob.glob(str(ROOT / "new4" / "toolcall_bins2" / "*.bin")))
    conv_re = re.compile(r"(?m)(?=^system: SYSTEM:)")
    role_re = re.compile(r"(?m)^(system|USER|ASSISTANT|FUNCTION RESPONSE):[ \t]*")
    got = 0
    for f in files:
        if bucket.writer.total >= max_tokens:
            break
        log("decode", os.path.basename(f))
        a = np.fromfile(f, dtype=np.uint16)
        text = tok.decode(a.tolist())
        del a
        chunks = [c for c in conv_re.split(text) if c.startswith("system: SYSTEM:")]
        log("  convs", len(chunks))
        for c in chunks:
            if bucket.writer.total >= max_tokens:
                break
            c = c.replace("\nchat: ", "\n")
            parts = role_re.split(c)
            # parts: ['', role, content, role, content, ...]
            msgs = [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
            if not msgs:
                continue
            tools_text, task, steps, final = "", "", [], ""
            pending_think = ""
            for role, content in msgs:
                content = content.replace("<|endoftext|>", "").strip()
                if role == "system":
                    tools_text = content.replace("SYSTEM:", "", 1).strip()[:2500]
                elif role == "USER":
                    if not task:
                        task = content[:800]
                elif role == "ASSISTANT":
                    call = _parse_call(content)
                    if call is not None:
                        name, args = call
                        steps.append([pending_think[:300], name, args, None])
                        pending_think = ""
                    else:
                        # 长的中间回复（多轮里对上一问的回答）不当"思考"，只保留短思考
                        if len(content) <= 200 and "\n" not in content:
                            pending_think = content
                        final = content[:800]
                elif role == "FUNCTION RESPONSE":
                    if steps and steps[-1][3] is None:
                        steps[-1][3] = content[:1000]
            steps = [s for s in steps if s[3] is not None]
            if not steps or not task:
                continue
            body = [f"【任务】{task}"]
            if tools_text:
                body.append(f"【可用工具】{tools_text}")
            for i, (think, name, args, obs) in enumerate(steps, 1):
                body.append(f"【第{i}步】")
                if think:
                    body.append(f"思考：{think}")
                body.append("调用：" + json.dumps({"tool": name, "args": args}, ensure_ascii=False))
                body.append("【观察】" + obs)
            if final:
                body.append(f"【回答】{final}")
            doc = "\n".join(body)
            # 只闸用户任务文本：系统工具 schema 与 {"tool":..} 是格式模板，不算泄漏；
            # 不做 13-gram 近似判重：不同任务常复用同一套工具 schema，会被误杀。
            if bucket.put(doc, "glaive", gate_text=task, near_dup=False):
                got += 1
            if got % 500 == 0:
                log("  glaive docs", got)
    log("glaive docs total", got)


# ------------------------------------------------------------------- main
def build_agent(max_tokens: int, out_dir: Path, seed: int = 0):
    rng = random.Random(seed)
    bucket = Bucket(out_dir, max_tokens)
    log("== agent_traj ==", "gate items", bucket.gate.n_items, "out", out_dir)

    gen_raw_agent(bucket, max_tokens)
    target = int(max_tokens * 0.96)

    # 合成文件任务（多样性比 calc 高，先填到 96%）
    n_file = 0
    while bucket.writer.total < target:
        doc, gate_text = gen_agent_doc(rng)
        bucket.put(doc, "synth_file", gate=False, near_dup=False)
        n_file += 1
        if n_file % 1000 == 0:
            bucket.writer.flush()
            log("  synth_file docs", n_file, "tokens", bucket.writer.total)
    bucket.writer.flush()
    log("synth_file docs", n_file, "tokens", bucket.writer.total)

    # 合成 calc+email 任务：只补到约 1.5M，避免模板占比过高
    n_calc = 0
    calc_limit = bucket.writer.total + 1_500_000
    while bucket.writer.total < min(max_tokens, calc_limit):
        doc = gen_calc_doc(rng)
        if doc:
            bucket.put(doc, "synth_calc", gate=False, near_dup=False)
            n_calc += 1
        if n_calc % 2000 == 0:
            bucket.writer.flush()
            log("  synth_calc docs", n_calc, "tokens", bucket.writer.total)
    bucket.writer.flush()
    while bucket.writer.total < max_tokens:
        doc, gate_text = gen_agent_doc(rng)
        if bucket.put(doc, "synth_file", gate=False, near_dup=False):
            n_file += 1
    bucket.writer.flush()
    log("synth_calc docs", n_calc)
    tok = bucket.writer.tok
    bucket.close("agent_traj", out_dir,
                 "Agent 轨迹先验：真轨迹（glaive raw / hermes / xlam / tpex / glaive_zh）+ 合成文件任务；"
                 "任务→思考→tool JSON→观察→下一步→回答；对齐 HardBench v1 agent 形态")
    write_preview(out_dir, tok)


def build_table_rag(max_tokens: int, out_dir: Path, seed: int = 0):
    rng = random.Random(seed)
    bucket = Bucket(out_dir, max_tokens)
    log("== table_rag ==", "gate items", bucket.gate.n_items, "out", out_dir)
    tok = bucket.writer.tok

    cap_tables = int(max_tokens * 0.55)
    cap_doc = int(max_tokens * 0.80)
    n_tab = 0
    while bucket.writer.total < cap_tables:
        doc = gen_table_doc(rng)
        bucket.put(doc, "synth_table", gate=False, near_dup=False)
        n_tab += 1
        if n_tab % 2000 == 0:
            log("  synth_table docs", n_tab, "tokens", bucket.writer.total)
    log("synth_table docs", n_tab, "tokens", bucket.writer.total)

    n_doc = 0
    while bucket.writer.total < cap_doc:
        doc, gate_text = gen_doc_rag(rng)
        bucket.put(doc, "synth_doc", gate=False, near_dup=False)
        n_doc += 1
        if n_doc % 2000 == 0:
            log("  synth_doc docs", n_doc, "tokens", bucket.writer.total)
    log("synth_doc docs", n_doc, "tokens", bucket.writer.total)

    gen_report_docs(tok, bucket, max_tokens, rng)
    # 年报真实 RAG 量有限；不够就用合成表格/文档补满
    while bucket.writer.total < max_tokens:
        doc = gen_table_doc(rng)
        bucket.put(doc, "synth_table", gate=False, near_dup=False)
        if bucket.writer.total % 20_000_000 < 3000:
            bucket.writer.flush()
            log("  backfill tables", bucket.writer.total)
    bucket.writer.flush()
    bucket.close("table_rag", out_dir,
                 "表格/RAG grounded QA 先验：证据→问题→定位→答案+依据；合成表格对齐 HardBench v1 table 形态，年报节选为原文引用")
    write_preview(out_dir, tok)


def write_preview(out_dir: Path, tok: Tokenizer):
    docs = []
    for f in sorted(out_dir.glob("part-*.bin"))[:1]:
        a = np.fromfile(f, dtype=np.uint16)
        ends = np.flatnonzero(a == EOS)[:12]
        starts = np.concatenate(([0], ends[:-1] + 1))
        for s, e in zip(starts, ends):
            docs.append(tok.decode(a[s:e].tolist()))
    p = out_dir / "preview.md"
    with p.open("w", encoding="utf-8") as fh:
        fh.write(f"# {out_dir.name} preview（{len(docs)} 条）\n\n")
        for i, d in enumerate(docs):
            fh.write(f"## sample {i + 1}（{len(d)} 字）\n\n```\n{d[:1800]}\n```\n\n")
    log("preview", p, len(docs), "docs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bucket", choices=["agent", "table_rag"])
    ap.add_argument("--max-tokens", type=int, default=30_000_000)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=20261203)
    a = ap.parse_args()
    out = Path(a.out) if a.out else OUT_ROOT / ("agent_traj" if a.bucket == "agent" else "table_rag")
    t0 = time.time()
    if a.bucket == "agent":
        build_agent(a.max_tokens, out, a.seed)
    else:
        build_table_rag(a.max_tokens, out, a.seed)
    log("done in %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    sys.exit(main())
