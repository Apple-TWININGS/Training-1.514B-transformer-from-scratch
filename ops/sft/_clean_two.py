"""SFT 两版清洗（v1 → v2）—— 2026-11-10

三条规则（用户 2026-11-10 拍板：方案 A）：

  ① 完全重复的「问+答」只留一份；
  ② 同一个问题最多留 K 个**不同**答案（留最长的那些 —— 信息量最大）；
     代码类 tag（`code*` / `debug`）K=1：代码版里那 3 份是"份额手段"，
     去掉之后由训练器的 `--mix` 权重补回来（见 ops/train/_sft_from_ckpt_051.py）；
  ③ 空答案 / 少于 10 字的答案丢掉。

为什么两遍扫描：第一遍只决定"哪些 (prompt, answer) 活下来"（只存哈希，几十 MB），
第二遍按决定结果写出 —— 单遍要把整份 700MB 的答案都留在内存里，15.9GB 的机器会炸。
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

CHUNK = 8 << 20
KEEP1_PREFIX = ("code",)
KEEP1_EXACT = ("debug",)


class Reader:
    """流式迭代 {"sft":[{...},{...}]}；内存 = 一个 chunk + 一条记录。"""

    def __init__(self, path, chunk=CHUNK):
        self.f = open(path, "rb")
        self.chunk = chunk
        self.buf = b""
        self.pos = 0
        self.eof = False
        self.dec = json.JSONDecoder()
        self._more()
        self.pos = self.buf.find(b"[") + 1

    def _more(self):
        c = self.f.read(self.chunk)
        if not c:
            self.eof = True
            return False
        self.buf = self.buf[self.pos:] + c
        self.pos = 0
        return True

    def __iter__(self):
        while True:
            i = self.pos
            while True:
                while i < len(self.buf) and self.buf[i:i + 1] in b" \t\r\n,":
                    i += 1
                self.pos = i
                if i < len(self.buf):
                    if self.buf[i:i + 1] == b"]":
                        return
                    break
                if self.eof:
                    return
                self._more()
                i = self.pos
            width = 4096
            while True:
                end = min(len(self.buf), i + width)
                try:
                    txt = self.buf[i:end].decode("utf-8")
                    obj, n = self.dec.raw_decode(txt)
                except (ValueError, UnicodeDecodeError):
                    if end >= len(self.buf):
                        if not self._more():
                            raise
                        i = self.pos
                        width = 4096
                        continue
                    width *= 2
                    continue
                self.pos = i + len(txt[:n].encode("utf-8"))
                yield obj
                break


def keep_for(tag: str) -> int:
    return 1 if (tag.startswith(KEEP1_PREFIX) or tag in KEEP1_EXACT) else 2


def clean(src: pathlib.Path, dst: pathlib.Path | None, dry: bool) -> dict:
    t0 = time.time()

    # ---------- 第一遍：决定哪些 (prompt, answer) 活下来 ----------
    cand: dict[int, list] = {}          # prompt-hash -> [(len, answer-hash)]
    stats = collections.defaultdict(lambda: collections.Counter())
    seen_pair: set = set()
    total = 0
    for rec in Reader(src):
        total += 1
        p = str(rec.get("prompt") or "").strip()
        a = str(rec.get("answer") or "")
        tag = str(rec.get("tag") or "?")
        st = stats[tag]
        st["in"] += 1
        if not p or not a.strip() or len(a) < 10:
            st["drop_short"] += 1
            continue
        hp, ha = hash(p), hash(a)
        if (hp, ha) in seen_pair:
            st["drop_dup_pair"] += 1
            continue
        seen_pair.add((hp, ha))
        lst = cand.setdefault(hp, [])
        lst.append((len(a), ha))
        if len(lst) > 8:
            lst.sort(reverse=True)
            del lst[3:]

    kept: dict[int, set] = {}
    for hp, lst in cand.items():
        lst.sort(reverse=True)
        kept[hp] = {ha for _, ha in lst[:2]}    # 先留最多 2 个，按 tag 再收
    # 第二遍才知道 tag 的 K，所以第一遍只做粗筛（≤2），第二遍严格执行
    n_cand = sum(len(v) for v in kept.values())

    # ---------- 第二遍：写出 + 严格按 tag 的 K 截断 ----------
    out_f = None
    written = 0
    per_prompt_written: dict[int, int] = collections.Counter()
    seen_pair2: set = set()
    if not dry:
        out_f = open(dst, "w", encoding="utf-8", newline="\n")
        out_f.write('{"sft": [')
    first = True
    for rec in Reader(src):
        p = str(rec.get("prompt") or "").strip()
        a = str(rec.get("answer") or "")
        tag = str(rec.get("tag") or "?")
        if not p or not a.strip() or len(a) < 10:
            continue
        hp, ha = hash(p), hash(a)
        if ha not in kept.get(hp, ()):
            #: 第一遍按「每题留最长 2 个」粗筛时就落选的，这里补记成 drop_cap，
            #: 否则 total_in - written 对不上账（61,522 里只记了 118 条）。
            stats[tag]["drop_cap"] += 1
            continue
        if (hp, ha) in seen_pair2:
            continue
        seen_pair2.add((hp, ha))
        k = keep_for(tag)
        if per_prompt_written[hp] >= k:
            stats[tag]["drop_cap"] += 1
            continue
        per_prompt_written[hp] += 1
        stats[tag]["out"] += 1
        written += 1
        if out_f is not None:
            out_f.write(("" if first else ", ") + json.dumps(rec, ensure_ascii=False))
            first = False
    if out_f is not None:
        out_f.write("]}\n")
        out_f.close()

    report = {
        "src": str(src), "dst": str(dst) if dst else None, "dry": dry,
        "total_in": total, "written": written,
        "drop_short": sum(s["drop_short"] for s in stats.values()),
        "drop_dup_pair": sum(s["drop_dup_pair"] for s in stats.values()),
        "drop_cap": sum(s["drop_cap"] for s in stats.values()),
        "by_tag": {k: dict(v) for k, v in sorted(stats.items(), key=lambda kv: -kv[1]["in"])},
        "seconds": round(time.time() - t0, 1),
        "rule": {"keep1_prefix": list(KEEP1_PREFIX), "keep1_exact": list(KEEP1_EXACT),
                 "default_keep": 2, "min_answer_chars": 10},
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--report", default="")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    dst = pathlib.Path(a.out) if a.out else None
    rep = clean(src, dst, a.dry)
    if a.report:
        pathlib.Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("src", "total_in", "written", "drop_short",
                                          "drop_dup_pair", "drop_cap", "seconds")},
                     ensure_ascii=False, indent=2))
    for tag, s in list(rep["by_tag"].items())[:12]:
        print(f"  {tag[:22]:22s} in={s.get('in',0):>7,} out={s.get('out',0):>7,}"
              f" dup={s.get('drop_dup_pair',0):>6,} cap={s.get('drop_cap',0):>6,}")


if __name__ == "__main__":
    main()
