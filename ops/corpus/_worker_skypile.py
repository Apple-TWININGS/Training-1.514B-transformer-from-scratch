# -*- coding: utf-8 -*-
"""SkyPile-150B -> token bin（worker 端，单进程串行，8 线程分词）。

## 流水线（一批一轮，边下边删）

    探仓库 -> 选一批文件（跨时间桶轮转）-> 下载 + sha256 校验
      -> 首文件落地即做内容预验（不合格整批作废，省下剩下的带宽）
      -> pass1 抽样定 rep4 cap = max(0.12, 该批实测 p97)
      -> pass2 全批过闸 + 切 token + 四断言落盘
      -> 第五项对账（行数完整 / 闸内闭合 / 篇均区间 / 分片和 / 磁盘字节 vs 账面）
      -> 删 JSONL -> 写 manifest -> 打一行 BATCH_REPORT

## 断电保护（v2）

worker 是一台笔记本，实测在 04:39 睡着过 2 小时 14 分，进程被冻结。
所以落盘粒度从「一批」缩到「一个源文件」：

  · 每个 raw 文件处理完 -> `flush_sync()`（flush+fsync 分片）-> 写 `open_shard` 快照
    -> 记 `done_files` -> **原子写 state** -> 删 raw -> 存去重状态
  · 每写满一个分片 -> 四断言 -> `os.replace` -> 记进 `state["shards"]`
    -> `cum_tokens += tokens` -> **立刻 `assert_disk_tokens`** -> 原子写 state
  · 启动自检：`state.shards` 与磁盘 .bin **逐字比对**，不等就拒绝启动（不盲续）
  · 续跑：`open_shard` 的 `.tmp` 先**截断到快照字节数**再追加 ——
    崩溃时可能落下了「写了一半的那篇」，而它的去重登记已随进程丢失

## 为什么是 JSONL 不是 parquet

`Skywork/SkyPile-150B` 实际发布的是 437 个 `data/<年-周>_zh_{head,middle}_*.jsonl`，
单字段 `text`，共 619.6 GB。任务书写的是 parquet，实测不是 —— 按实际的来。

## 用法

    python _worker_skypile.py --dry-plan              # 只看选片计划
    python _worker_skypile.py --max-batches 1         # 只跑一批（验流水线）
    python _worker_skypile.py --max-tokens 10000000000
    python _worker_skypile.py --adopt-orphan-shard    # 收养崩溃留下的孤儿分片（会自验）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _worker_common as C

EP = "https://hf-mirror.com"
REPO = "Skywork/SkyPile-150B"
RESOLVE = "%s/datasets/%s/resolve/main/" % (EP, REPO)

TREE_PATH = os.path.join(C.WORK_DIR, "skypile_tree.json")
STATE_PATH = os.path.join(C.WORK_DIR, "skypile_state.json")
DEDUP_DIR = os.path.join(C.WORK_DIR, "skypile_dedup")
PROFILE_OUT = os.path.join(C.OUT_DIR, "skypile")

GB = 1024.0 ** 3
MB = 1024.0 ** 2


# ---------------------------------------------------------------- 仓库

def load_tree(refresh: bool = False) -> list[dict]:
    if refresh or not os.path.isfile(TREE_PATH):
        C.say("fetching repo tree from %s" % EP)
        tree = C.fetch_json("%s/api/datasets/%s/tree/main?recursive=true"
                            % (EP, REPO))
        files = []
        for t in tree:
            if t.get("type") != "file" or not t["path"].startswith("data/"):
                continue
            lfs = t.get("lfs") or {}
            files.append({"path": t["path"],
                          "size": int(lfs.get("size") or t.get("size") or 0),
                          "sha256": lfs.get("oid")})
        files.sort(key=lambda f: f["path"])
        with open(TREE_PATH, "w", encoding="utf-8") as f:
            json.dump({"repo": REPO, "fetched_utc": C.now_utc(),
                       "files": files}, f, ensure_ascii=False)
        return files
    with open(TREE_PATH, encoding="utf-8") as f:
        return json.load(f)["files"]


def plan_order(files: list[dict]) -> list[dict]:
    """跨时间桶轮转排片 —— 不能把一整批都下成同一周的数据。

    437 个文件按 `<年-周>_zh_{head,middle}` 命名，共 20 个时间桶。
    朴素的 sorted() 会把前 12 个文件全排成 2020-40 那一周，于是「10B 语料」
    实际上只有一周的互联网 —— 那是最坏的一种静默偏差：数字好看，覆盖面是假的。
    """
    buckets: dict[str, dict[str, list[dict]]] = {}
    for f in files:
        base = f["path"].split("/")[-1]
        date = base.split("_")[0]
        kind = ("head" if "_head_" in base
                else "middle" if "_middle_" in base else "other")
        buckets.setdefault(date, {}).setdefault(kind, []).append(f)
    for d in buckets:
        for k in buckets[d]:
            buckets[d][k].sort(key=lambda x: x["path"])
    plan: list[dict] = []
    r = 0
    while True:
        added = 0
        for date in sorted(buckets):
            for kind in ("head", "middle", "other"):
                lst = buckets[date].get(kind, [])
                if r < len(lst):
                    plan.append(lst[r])
                    added += 1
        if not added:
            break
        r += 1
    return plan


# ---------------------------------------------------------------- 状态

def load_state() -> dict:
    if os.path.isfile(STATE_PATH):
        with open(STATE_PATH, encoding="utf-8") as f:
            st = json.load(f)
    else:
        st = {"done_files": {}, "failed_files": {}, "batches": [],
              "shards": [], "open_shard": None, "cum_tokens": 0,
              "cum_docs": 0, "shard_index": 0, "started_utc": C.now_utc()}
    return migrate_state(st)


def migrate_state(st: dict) -> dict:
    """把 v1 的 state（分片只记在 batches[].shards 里）升成 v2（顶层 shards）。

    为什么要升：v1 在**整批结束时**才记分片，所以「分片已写出、批次还没记账」
    这个窗口里崩溃会让磁盘上多出一个 state 不知道的 .bin —— 那正是续跑最危险的状态。
    """
    st.setdefault("shards", [])
    st.setdefault("open_shard", None)
    st.setdefault("done_files", {})
    st.setdefault("failed_files", {})
    st.setdefault("batches", [])
    if not st["shards"]:
        for b in st["batches"]:
            for s in b.get("shards", []):
                st["shards"].append({"file": s["file"], "tokens": s["tokens"],
                                     "docs": s["docs"], "bytes": s["bytes"],
                                     "sha256": s.get("sha256"),
                                     "batch": b.get("batch")})
    st["shards"].sort(key=lambda s: s["file"])
    tot = sum(int(s["tokens"]) for s in st["shards"])
    if tot != int(st.get("cum_tokens", 0)):
        C.say("WARN state.cum_tokens=%s != sum(shards)=%d (migration)"
              % (st.get("cum_tokens"), tot))
    st["cum_tokens"] = tot
    st["cum_docs"] = sum(int(s["docs"]) for s in st["shards"]) or \
        int(st.get("cum_docs", 0))
    st["shard_index"] = max(
        [int(s["file"].split("-")[1].split(".")[0]) + 1
         for s in st["shards"] if "-" in s["file"]] or [0])
    return st


def save_state(st: dict) -> None:
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, STATE_PATH)


def load_dedup() -> tuple[C.ExactSet, C.BitSet]:
    os.makedirs(DEDUP_DIR, exist_ok=True)
    ex = C.ExactSet.load(os.path.join(DEDUP_DIR, "exact.u64"))
    ga = C.BitSet.load(os.path.join(DEDUP_DIR, "g16_a.bit"), 1 << 30)
    C.say("dedup state: exact=%d doc-hashes, g16 bitset=128 MB" % len(ex))
    return ex, ga


def save_dedup(ex: C.ExactSet, ga: C.BitSet) -> None:
    os.makedirs(DEDUP_DIR, exist_ok=True)
    ex.save(os.path.join(DEDUP_DIR, "exact.u64"))
    ga.save(os.path.join(DEDUP_DIR, "g16_a.bit"))


def adopt_orphan_shards(st: dict) -> int:
    """收养崩溃留下的、state 里没有的 .bin 分片 —— 但**先自己验一遍**。

    为什么能验：分片里每篇后面都有 EOS(=1)，所以「篇数」可以从字节里恢复
    （`count_nonzero(arr == 1)`），不需要 state 的记忆。于是三件事都能查：
    字节数偶数、末 token 是 EOS、EOS 个数即篇数。
    这三个都过，就等于「这个分片自己证明了自己是完整的」。
    """
    recorded = {s["file"] for s in st["shards"]}
    if not os.path.isdir(PROFILE_OUT):
        return 0
    orphans = [n for n in sorted(os.listdir(PROFILE_OUT))
               if n.endswith(".bin") and n not in recorded]
    adopted = 0
    for name in orphans:
        p = os.path.join(PROFILE_OUT, name)
        size = os.path.getsize(p)
        if size % 2 != 0:
            raise SystemExit("ADOPT FAIL %s: odd byte size %d" % (name, size))
        tokens = size // 2
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        try:
            last = int(arr[-1]) if arr.size else -1
            docs = int(np.count_nonzero(arr == EOS_CONST))
        finally:
            del arr
        if last != EOS_CONST:
            raise SystemExit("ADOPT FAIL %s: last token %d != EOS" % (name, last))
        rec = {"file": name, "tokens": tokens, "docs": docs, "bytes": size,
               "sha256": C.sha256_file(p), "batch": "adopted"}
        st["shards"].append(rec)
        st["shards"].sort(key=lambda s: s["file"])
        st["cum_tokens"] += tokens
        st["cum_docs"] += docs
        adopted += 1
        C.say("  ADOPTED %s  tok=%d docs=%d bytes=%d (self-verified: even size, "
              "last=EOS, docs=EOS count)" % (name, tokens, docs, size))
    if adopted:
        st["shard_index"] = max(
            [int(s["file"].split("-")[1].split(".")[0]) + 1
             for s in st["shards"] if "-" in s["file"]] or [0])
        save_state(st)
    return adopted


EOS_CONST = C.EOS


# ---------------------------------------------------------------- 抽样

def _text_of(raw: bytes) -> str | None:
    s = raw.strip()
    if not s:
        return None
    try:
        o = json.loads(s.decode("utf-8", "replace"))
    except Exception:
        return None
    t = o.get("text") if isinstance(o, dict) else None
    if isinstance(t, str) and t.strip():
        return t
    return None


def quick_sample(files: list[dict], per_file_docs: int = 400,
                 head_mb: int = 6) -> list[str]:
    """从每个文件**头部**读一小段取样本（< 100 MB），不必等 17 GB 下完。

    局限：样本来自文件开头，不是全批均匀抽样。所以写进 manifest 的
    `content_verified` 用的是 pass2 全批均匀抽样（见 verify_sample），
    这里只用来「先卡一道」和定 rep4 cap。
    """
    out: list[str] = []
    for f in files:
        local = os.path.join(C.RAW_DIR, f["path"].split("/")[-1])
        if not os.path.isfile(local):
            continue
        try:
            with open(local, "rb") as fh:
                blob = fh.read(head_mb << 20)
        except OSError:
            continue
        got = 0
        for _, raw in C.iter_jsonl_texts_bytes(blob):
            t = _text_of(raw)
            if t is None:
                continue
            out.append(t)
            got += 1
            if got >= per_file_docs:
                break
    return out


def _delta(after: dict, before: dict) -> dict:
    return {k: after[k] - before.get(k, 0) for k in after}


def _encode(tok, docs: list[str]) -> list[list[int]]:
    return [e.ids for e in tok.encode_batch(docs)]


# ---------------------------------------------------------------- 一批

def run_batch(batch_no: int, files: list[dict], tok, gate: C.Gate,
              st: dict, args: argparse.Namespace,
              save_dedup_fn) -> dict:
    t_batch = time.time()
    C.say("=" * 72)
    C.say("BATCH %d: %d files, %.2f GB planned"
          % (batch_no, len(files), sum(f["size"] for f in files) / GB))

    free = C.disk_free_gb("D:\\")
    C.say("disk free before batch: %.1f GB" % free)
    if free < args.min_free_gb:
        raise SystemExit("FATAL disk free %.1f GB < --min-free-gb %.1f"
                         % (free, args.min_free_gb))

    st_gate0 = dict(gate.stats)
    cum_start = st["cum_tokens"]

    # ---- 下载 ----
    got: list[dict] = []
    dl_bytes = 0
    dl_seconds = 0.0
    for i, f in enumerate(files, 1):
        name = f["path"].split("/")[-1]
        dest = os.path.join(C.RAW_DIR, name)
        if os.path.isfile(dest) and os.path.getsize(dest) == f["size"]:
            if args.reverify_cached:
                #: 非正常关机后不盲信「尺寸对就算对」：重算一次 sha256。
                #: 19 GB 约 60 秒，换的是「不会把半个文件当成好文件吃进语料」。
                #: 注意变量名不能叫 got —— 外层 got 是下载列表，撞名会把它覆盖成字符串。
                sha_local = C.sha256_file(dest)
                if sha_local != f["sha256"]:
                    C.say("  local %s sha256 MISMATCH -> re-download"
                          % name)
                    try:
                        os.remove(dest)
                    except OSError:
                        pass
                    rec = C.download_verify(RESOLVE + f["path"], dest,
                                            f["sha256"], label=name)
                else:
                    C.say("  [%d/%d] %s already local (%.2f GB) sha256 re-verified"
                          % (i, len(files), name, f["size"] / GB))
                    rec = {"path": dest, "bytes": f["size"],
                           "sha256": sha_local, "seconds": 0.0, "mbps": 0.0,
                           "verified": "cached"}
            else:
                C.say("  [%d/%d] %s already local (%.2f GB) -> reused"
                      % (i, len(files), name, f["size"] / GB))
                rec = {"path": dest, "bytes": f["size"], "sha256": f["sha256"],
                       "seconds": 0.0, "mbps": 0.0, "verified": "cached"}
        else:
            C.say("  [%d/%d] downloading %s (%.2f GB)"
                  % (i, len(files), name, f["size"] / GB))
            rec = C.download_verify(RESOLVE + f["path"], dest, f["sha256"],
                                    label=name)
            C.say("    done %.2f GB in %.0fs (%.2f MB/s) sha256=%s"
                  % (rec["bytes"] / GB, rec["seconds"], rec["mbps"],
                     rec["sha256"][:16]))
        got.append({"meta": f, "local": dest, **rec})
        dl_bytes += rec["bytes"]
        dl_seconds += rec["seconds"]

        if i == 1 and args.precheck_first:
            sample = quick_sample([f], per_file_docs=3000, head_mb=24)
            cv = C.content_verify(sample, "precheck")
            C.say("  precheck %s: n=%d cjk_mean=%.3f len_med=%d verdict=%s"
                  % (name, cv["n_sampled"], cv["cjk_ratio_mean"],
                     cv["len_chars_median"], cv["verdict"]))
            if cv["veto"]:
                C.say("  VETO cjk_ratio_mean=%.3f < 0.60 -> abandon batch,"
                      " stop downloading the rest" % cv["cjk_ratio_mean"])
                return {"batch": batch_no, "aborted": True,
                        "reason": "content_veto_precheck", "precheck": cv,
                        "files": [g["meta"]["path"] for g in got]}

    for g in got:
        if not (g["verified"] is True or g["verified"] == "cached"):
            raise SystemExit("FATAL sha256 not verified: %s" % g["meta"]["path"])

    # ---- pass1: rep4 cap ----
    sub = quick_sample([g["meta"] for g in got], per_file_docs=300, head_mb=8)
    if not sub:
        raise SystemExit("FATAL no samples for rep4 cap")
    reps = np.array([C.char_rep4(t) for t in sub])
    p97 = float(np.percentile(reps, 97))
    cap = max(args.rep_floor, p97)
    gate.rep4_cap = cap
    C.say("rep4 sample n=%d mean=%.4f p97=%.4f -> cap=%.4f (floor %.3f)"
          % (len(sub), float(reps.mean()), p97, cap, args.rep_floor))

    # ---- 打开/续开分片 ----
    resume = st.get("open_shard")
    if resume:
        C.say("  RESUMING open shard %s at %d tok / %d docs (truncate to %d B)"
              % (resume["file"], resume["tokens"], resume["docs"],
                 resume["tokens"] * 2))
        writer = C.ShardWriter(PROFILE_OUT, resume["file"], resume=resume)
        shard_idx = st["shard_index"]
    else:
        shard_idx = st["shard_index"]
        writer = C.ShardWriter(PROFILE_OUT, "train-%05d.bin" % shard_idx)
    baseline_open = writer.tokens
    shards_closed: list[dict] = []

    batch_produced = 0        # 本次运行真正新写的 token
    rows_total = 0
    blank = 0
    bad = 0
    newlines = 0
    verify_sample: list[str] = []
    pending: deque = deque()
    pass_buf: list[str] = []
    pool = ThreadPoolExecutor(max_workers=args.threads)
    last_say = [time.time()]

    def close_shard() -> None:
        """四断言 -> os.replace -> 记 state -> 立刻与磁盘对账。"""
        nonlocal writer, shard_idx
        rec = writer.close_and_verify()
        shards_closed.append(rec)
        st["shards"].append({"file": rec["file"], "tokens": rec["tokens"],
                             "docs": rec["docs"], "bytes": rec["bytes"],
                             "sha256": rec["sha256"], "batch": batch_no})
        st["shards"].sort(key=lambda s: s["file"])
        st["cum_tokens"] += rec["tokens"]
        st["cum_docs"] += rec["docs"]
        st["open_shard"] = None
        shard_idx += 1
        st["shard_index"] = shard_idx
        save_state(st)
        n = C.assert_disk_tokens(PROFILE_OUT, st["cum_tokens"],
                                 "shard %s close" % rec["file"])
        C.say("  shard closed: %s %.3fB tok %d docs %.2f GB | "
              "state.cum=%d == disk/2 (shards=%d) OK"
              % (rec["file"], rec["tokens"] / 1e9, rec["docs"],
                 rec["bytes"] / GB, st["cum_tokens"], n))
        writer = C.ShardWriter(PROFILE_OUT, "train-%05d.bin" % shard_idx)
        st["open_shard"] = writer.snapshot()
        save_state(st)

    def drain(one: bool = False) -> None:
        nonlocal batch_produced
        while pending and (one or len(pending) > args.threads):
            ids_batch = pending.popleft().result()
            one = False
            if not ids_batch:
                continue
            while ids_batch:
                room = C.SHARD_TOKENS - writer.tokens
                if room <= 0:
                    close_shard()
                    room = C.SHARD_TOKENS
                take: list[list[int]] = []
                used = 0
                for ids in ids_batch:
                    need = len(ids) + 1
                    if used + need > room and take:
                        break
                    take.append(ids)
                    used += need
                if take:
                    writer.add(take)
                    batch_produced += used
                ids_batch = ids_batch[len(take):]
                if ids_batch:
                    close_shard()      # 装不下说明这片满了

    def checkpoint(f: dict, g: dict) -> None:
        """一个源文件的边界 = 一个断电安全点。"""
        drain()
        writer.flush_sync()
        st["open_shard"] = writer.snapshot()
        st["done_files"][f["path"]] = {"sha256": g["sha256"],
                                       "bytes": g["bytes"], "batch": batch_no}
        save_state(st)
        try:
            os.remove(g["local"])
        except OSError as e:
            C.say("  WARN cannot delete %s: %s" % (g["local"], e))
        save_dedup_fn()
        C.say("  checkpoint: file=%s open=%s %dB cum_closed=%.3fB produced=%.3fB"
              % (f["path"].split("/")[-1], st["open_shard"]["file"],
                 st["open_shard"]["tokens"] * 2, st["cum_tokens"] / 1e9,
                 batch_produced / 1e9))

    for g in got:
        local = g["local"]
        if not os.path.isfile(local):
            C.say("  SKIP %s (already consumed & deleted)" % local)
            continue
        nl = 0
        with open(local, "rb") as fh:
            while True:
                b = fh.read(8 << 20)
                if not b:
                    break
                nl += b.count(b"\n")
        newlines += nl
        for line_no, raw in C.iter_jsonl_texts(local):
            rows_total += 1
            if not raw.strip():
                blank += 1
                continue
            t = _text_of(raw)
            if t is None:
                bad += 1
                continue
            if (line_no % args.verify_stride) == 0 and \
                    len(verify_sample) < args.verify_docs:
                verify_sample.append(t)
            keep, _why = gate.check(t)
            if not keep:
                continue
            pass_buf.append(t)
            if len(pass_buf) >= args.encode_batch:
                pending.append(pool.submit(_encode, tok, pass_buf))
                pass_buf = []
                drain()
                now = time.time()
                if now - last_say[0] > 30:
                    last_say[0] = now
                    dt = now - t_batch
                    C.say("    %.3fB tok kept=%d read=%d %.2f M tok/s %.1f min"
                          % (batch_produced / 1e9, gate.stats["kept"],
                             gate.stats["read"],
                             batch_produced / 1e6 / max(dt, 1e-9), dt / 60))
        if pass_buf:
            pending.append(pool.submit(_encode, tok, pass_buf))
            pass_buf = []
        checkpoint(g["meta"], g)
    while pending:
        drain(one=True)
    pool.shutdown(wait=True)

    # 批尾：把当前开着的分片也关掉（半片比没有更危险），但只有真的有内容才关
    if writer.docs > 0 and writer.tokens > baseline_open:
        close_shard()
    else:
        writer.flush_sync()
        st["open_shard"] = writer.snapshot()
        save_state(st)

    # ---- 第五项对账 ----
    d = _delta(gate.stats, st_gate0)
    drops = sum(v for k, v in d.items() if k.startswith("drop_"))
    if abs(rows_total - newlines) > 1:
        raise SystemExit("ASSERT5-rows FAIL: parsed=%d newlines=%d (delta %d)"
                         % (rows_total, newlines, rows_total - newlines))
    C.assert_accounting(rows_total, d["read"], blank + bad, "batch%d/stream" % batch_no)
    if d["read"] != d["kept"] + drops:
        raise SystemExit("ASSERT5-gate FAIL: read=%d kept=%d dropped=%d"
                         % (d["read"], d["kept"], drops))
    C.assert_tokens_bracket(batch_produced, d["chars_kept"], "batch%d" % batch_no)
    closed_tok = sum(s["tokens"] for s in shards_closed)
    C.assert_cumulative(cum_start, closed_tok, st["cum_tokens"], "batch%d" % batch_no)
    C.assert_disk_tokens(PROFILE_OUT, st["cum_tokens"], "batch%d" % batch_no)
    C.say("  assert5 OK: rows=%d newlines=%d kept=%d dropped=%d produced=%d "
          "closed=%d cum=%d (bracket %d..%d) disk==accounting"
          % (rows_total, newlines, d["kept"], drops, batch_produced,
             closed_tok, st["cum_tokens"], d["chars_kept"] // 16,
             d["chars_kept"]))

    # ---- 内容验证（全批均匀抽样）----
    cv = C.content_verify(verify_sample, "batch%d" % batch_no)
    C.say("  content_verified n=%d cjk_mean=%.3f cjk_med=%.3f len_med=%d "
          "rep4_p97=%.3f verdict=%s"
          % (cv["n_sampled"], cv["cjk_ratio_mean"], cv["cjk_ratio_median"],
             cv["len_chars_median"], cv["rep4_p97"], cv["verdict"]))
    C.say("  garbage_share %s" % json.dumps(cv["garbage_share"]))
    C.say("  deleted raw per-file during processing; disk free=%.1f GB"
          % C.disk_free_gb("D:\\"))

    report = {
        "batch": batch_no,
        "files": [{"path": g["meta"]["path"], "bytes": g["bytes"],
                   "sha256": g["sha256"], "seconds": g["seconds"],
                   "mbps": g["mbps"]} for g in got],
        "files_count": len(got),
        "raw_bytes": dl_bytes,
        "raw_gb": round(dl_bytes / GB, 2),
        "download_seconds": round(dl_seconds, 1),
        "download_mbps": round(dl_bytes / MB / max(dl_seconds, 1e-9), 2),
        "rows": rows_total,
        "newlines": newlines,
        "blank_or_bad": blank + bad,
        "docs_in": d["read"],
        "docs_kept": d["kept"],
        "dropped": {k: v for k, v in d.items()
                    if k.startswith("drop_") or k.startswith("overlap_")
                    or k == "resid_partial"},
        "keep_rate": round(d["kept"] / max(d["read"], 1), 4),
        "chars_kept": d["chars_kept"],
        "tokens_produced_this_run": batch_produced,
        "tokens_closed_in_batch": closed_tok,
        "tok_per_char": round(batch_produced / max(d["chars_kept"], 1), 4),
        "rep4_cap": round(cap, 4),
        "content_verified": cv,
        "dedup_residual_rate": round(d["resid_partial"] / max(d["kept"], 1), 6),
        "dedup_overlap_hist": gate.overlap_hist(),
        "shards": shards_closed,
        "seconds": round(time.time() - t_batch, 1),
        "cum_tokens": st["cum_tokens"],
        "open_shard": st.get("open_shard"),
    }
    st["batches"].append(report)
    save_state(st)
    return report


# ---------------------------------------------------------------- manifest

def write_manifest(tok_md5: str, tok_vocab: int, st: dict) -> dict:
    os.makedirs(PROFILE_OUT, exist_ok=True)
    shards = [{"file": s["file"], "tokens": s["tokens"], "docs": s["docs"],
               "bytes": s["bytes"], "sha256": s.get("sha256"),
               "batch": s.get("batch")} for s in st["shards"]]
    tot_tok = sum(int(s["tokens"]) for s in shards)
    tot_doc = sum(int(s["docs"]) for s in shards)
    tot_bytes = sum(int(s["bytes"]) for s in shards)
    cvs = [b["content_verified"] for b in st["batches"]
           if isinstance(b.get("content_verified"), dict) and b["content_verified"]]
    resid = [b["dedup_residual_rate"] for b in st["batches"]
             if isinstance(b.get("dedup_residual_rate"), (int, float))]
    cjk = [c["cjk_ratio_mean"] for c in cvs]
    man = {
        "dataset": "skypile-150b",
        "repo": REPO,
        "source_format": "jsonl",
        "source_field": "text",
        "tokenizer": {"path": "D:/data/scripts/tokenizer65k.json",
                      "md5": tok_md5, "vocab_size": tok_vocab, "eos": C.EOS,
                      "dtype": "uint16"},
        "generated_utc": C.now_utc(),
        "started_utc": st.get("started_utc"),
        "durability": {
            "checkpoint_granularity": "per source file",
            "state_write": "state.json.tmp -> fsync -> os.replace",
            "shard_write": "work/*.bin.tmp -> 4 asserts -> os.replace",
            "resume": "open_shard truncated to snapshot bytes, then appended",
            "startup_self_check": "state.shards vs on-disk .bin byte-for-byte",
        },
        "gates": {
            "min_cjk_chars": 200,
            "min_cjk_ratio": 0.50,
            "rep4_cap_rule": "max(0.12, batch p97 of char-4gram repetition)",
            "exact_dedup": "blake2b-64 over whitespace-normalised text",
            "near_dup": "MinHash sketch of char 16-grams (32 smallest hashes, "
                        "content-addressed not positional) -> drop if >= 0.80 "
                        "of the sketch already seen",
            "dedup_scope": "global across batches (state persisted on D:)",
        },
        #: 不写 `dedup_checked`（布尔是自我声明）。写实测残留率。
        "dedup_residual_rate": round(float(np.mean(resid)), 6) if resid else None,
        "content_verified": bool(cvs) and all(bool(c.get("ok")) for c in cvs),
        "content_verified_summary": {
            "batches": len(cvs),
            "cjk_ratio_mean_avg": round(float(np.mean(cjk)), 4) if cjk else None,
            "cjk_ratio_min_batch": round(float(np.min(cjk)), 4) if cjk else None,
        },
        "content_verified_detail": cvs,
        "shards": shards,
        "totals": {"tokens": tot_tok, "docs": tot_doc, "bytes": tot_bytes,
                   "tokens_from_state": st["cum_tokens"],
                   "open_shard_tokens": (st.get("open_shard") or {}).get("tokens", 0)},
        "batches": [{k: v for k, v in b.items() if k != "shards"}
                    for b in st["batches"]],
    }
    if tot_tok != st["cum_tokens"]:
        raise SystemExit("ASSERT5-manifest FAIL: shards=%d state=%d"
                         % (tot_tok, st["cum_tokens"]))
    p = os.path.join(PROFILE_OUT, "manifest.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return man


# ---------------------------------------------------------------- main

def main() -> int:
    C.setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=r"D:\data\scripts\tokenizer65k.json")
    ap.add_argument("--max-tokens", type=int, default=10_000_000_000)
    ap.add_argument("--files-per-batch", type=int, default=12)
    ap.add_argument("--batch-gb", type=float, default=17.0)
    ap.add_argument("--max-batches", type=int, default=0, help="0 = unlimited")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--encode-batch", type=int, default=512)
    ap.add_argument("--rep-floor", type=float, default=0.12)
    ap.add_argument("--verify-docs", type=int, default=4000)
    ap.add_argument("--verify-stride", type=int, default=257)
    ap.add_argument("--min-free-gb", type=float, default=40.0)
    ap.add_argument("--precheck-first", action="store_true", default=True)
    ap.add_argument("--dry-plan", action="store_true")
    ap.add_argument("--refresh-tree", action="store_true")
    ap.add_argument("--adopt-orphan-shard", action="store_true")
    ap.add_argument("--reverify-cached", action="store_true")
    ap.add_argument("--skip-selfcheck", action="store_true")
    args = ap.parse_args()

    C.ensure_dirs()
    os.makedirs(PROFILE_OUT, exist_ok=True)
    os.makedirs(DEDUP_DIR, exist_ok=True)

    if not os.path.isfile(args.tok):
        raise SystemExit("FATAL tokenizer not found: %s" % args.tok)
    tok_md5 = C.md5_file(args.tok)
    C.say("tokenizer %s md5=%s" % (args.tok, tok_md5))
    if tok_md5 != C.TOKENIZER_MD5:
        raise SystemExit("FATAL tokenizer md5 %s != %s (corpus-65k 口径)"
                         % (tok_md5, C.TOKENIZER_MD5))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tok)
    vocab = tok.get_vocab_size(with_added_tokens=True)
    C.say("vocab=%d eos=%d threads=%d" % (vocab, C.EOS, args.threads))
    if vocab > 65536:
        raise SystemExit("FATAL vocab %d does not fit uint16" % vocab)

    st = load_state()
    C.say("state: shards=%d cum_tokens=%d (%.3fB) docs=%d shard_index=%d "
          "done_files=%d open_shard=%s"
          % (len(st["shards"]), st["cum_tokens"], st["cum_tokens"] / 1e9,
             st["cum_docs"], st["shard_index"], len(st["done_files"]),
             (st.get("open_shard") or {}).get("file")))

    if args.adopt_orphan_shard:
        n = adopt_orphan_shards(st)
        C.say("adopted %d orphan shard(s)" % n)

    if not args.skip_selfcheck:
        info = C.verify_state_vs_disk(PROFILE_OUT, st, "skypile")
        C.say("startup self-check OK: %d shards, %d tokens, %.2f GB on disk"
              % (info["shards"], info["tokens"], info["bytes"] / GB))

    files = load_tree(refresh=args.refresh_tree)
    plan = plan_order(files)
    todo = [f for f in plan if f["path"] not in st["done_files"]]
    C.say("repo files=%d plan=%d done=%d todo=%d"
          % (len(files), len(plan), len(st["done_files"]), len(todo)))

    if args.dry_plan:
        for i in range(0, min(len(todo), args.files_per_batch * 4),
                       args.files_per_batch):
            chunk = todo[i:i + args.files_per_batch]
            C.say("plan %d: %.2f GB (%d files): %s"
                  % (i // args.files_per_batch + 1,
                     sum(f["size"] for f in chunk) / GB, len(chunk),
                     ", ".join(f["path"].split("/")[-1] for f in chunk)))
        return 0

    ex, g16 = load_dedup()
    gate = C.Gate(rep4_cap=args.rep_floor, exact=ex, g16=g16)

    def _save_dedup() -> None:
        save_dedup(ex, g16)

    batch_no = len(st["batches"])
    ran = 0
    while todo:
        total_now = st["cum_tokens"] + (st.get("open_shard") or {}).get("tokens", 0)
        if total_now >= args.max_tokens:
            C.say("stop: reached --max-tokens (%d >= %d)"
                  % (total_now, args.max_tokens))
            break
        if args.max_batches and ran >= args.max_batches:
            C.say("stop: --max-batches %d reached" % args.max_batches)
            break
        chunk: list[dict] = []
        acc = 0.0
        while todo and len(chunk) < args.files_per_batch and acc < args.batch_gb * GB:
            f = todo.pop(0)
            chunk.append(f)
            acc += f["size"]
        if not chunk:
            break
        batch_no += 1
        rep = run_batch(batch_no, chunk, tok, gate, st, args, _save_dedup)
        ran += 1
        if rep.get("aborted"):
            C.say("BATCH_REPORT " + json.dumps(
                {"batch": batch_no, "aborted": True,
                 "reason": rep.get("reason")}, ensure_ascii=False))
            for f in chunk:
                st["failed_files"][f["path"]] = rep.get("reason")
            save_state(st)
            continue
        man = write_manifest(tok_md5, vocab, st)
        _save_dedup()
        C.say("BATCH_REPORT " + json.dumps({
            "batch": batch_no,
            "raw_gb": rep["raw_gb"],
            "download_mbps": rep["download_mbps"],
            "files": rep["files_count"],
            "rows": rep["rows"],
            "docs_in": rep["docs_in"],
            "docs_kept": rep["docs_kept"],
            "keep_rate": rep["keep_rate"],
            "tokens_produced": rep["tokens_produced_this_run"],
            "tokens_closed": rep["tokens_closed_in_batch"],
            "cum_tokens": rep["cum_tokens"],
            "tok_per_char": rep["tok_per_char"],
            "cjk_mean": rep["content_verified"]["cjk_ratio_mean"],
            "cjk_verdict": rep["content_verified"]["verdict"],
            "len_median": rep["content_verified"]["len_chars_median"],
            "rep4_cap": rep["rep4_cap"],
            "dedup_residual_rate": rep["dedup_residual_rate"],
            "seconds": rep["seconds"],
        }, ensure_ascii=False))
        C.say("progress: %.3fB closed / %.3fB target (%.1f%%)"
              % (man["totals"]["tokens"] / 1e9, args.max_tokens / 1e9,
                 100.0 * man["totals"]["tokens"] / args.max_tokens))

    save_state(st)
    C.say("DONE cum_closed=%d (%.3fB) open=%d docs=%d"
          % (st["cum_tokens"], st["cum_tokens"] / 1e9,
             (st.get("open_shard") or {}).get("tokens", 0), st["cum_docs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
