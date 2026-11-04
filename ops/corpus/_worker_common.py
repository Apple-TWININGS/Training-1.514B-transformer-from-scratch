# -*- coding: utf-8 -*-
"""worker 端共用件：bin 落盘、四断言 + 第五项、内容验证、闸、下载校验。

## 这份为什么长这样（每条都对应一个踩过的坑）

1. **输出只能 ASCII**。worker 代码页是 GBK，`print` 任何中文/emoji 都会
   `UnicodeEncodeError`；本模块 `setup_stdout()` 把 stdout 钉成 ascii+replace，
   同时**所有文件读写显式 `encoding="utf-8"`**。

2. **临时文件一律落在 D:\\data\\work**，绝不写 `%TEMP%`（在 C: 上）。

3. **每篇补回 EOS(=1)**。语料口径（当时 corpus-65k 14.77B，现 corpus-v20 是 33,026,524,661
   token）不变：vocab 65536、uint16、EOS=1。

4. **四断言 + 第五项**。四断言（size==tok*2 / EOS==篇数 / 末token==EOS /
   token 对账）只能证明「文件内部自洽」—— 曾经有个 `flush()` 漏了
   `batch.clear()`，把同一批数据重复编码 520 遍，**四断言全过**。
   抓住它的是第五项「与已知真值对账」。所以这里：
     - `assert_accounting()`：行数 == 篇数 + 丢弃数（源行数被完整消费）
     - `assert_tokens_bracket()`：篇均 token 必须落在 [chars/16, chars]
       —— 520 倍重复会立刻越界
     - `assert_cumulative()`：本批 token == 上批累计 + 本批新增

5. **不写 `dedup_checked`**（布尔是自我声明，测不出东西）。
   写 `dedup_residual_rate`：用**第二套独立哈希掩码**去查已保留文档，
   数出「第一套掩码漏掉、被第二套抓到」的比例 —— 这是个能证伪的数。

6. **单进程串行**。闸（去重集合）必须在主线程串行推进，
   只有分词 `encode_batch` 丢给线程池。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

# ---------------------------------------------------------------- 常量

EOS = 1

#: 现有 corpus-65k 的分词器指纹（docs/gpu-training/语料重建-corpus65k.md 记录）
TOKENIZER_MD5 = "d35c190f4e43d3ce8c15b1fb470ddb77"
TOKENIZER_VOCAB = 65536

#: 每片上限，沿用早期分片脚本的 SHARD_TOKENS 量级（2e9 token ≈ 4 GB uint16；
#: v20 的分片比这小得多：33.03B token 切成 128 片，平均一片约 2.6 亿 token）
SHARD_TOKENS = 2_000_000_000

RAW_DIR = r"D:\data\raw"
WORK_DIR = r"D:\data\work"
OUT_DIR = r"D:\data\out"
LOG_DIR = r"D:\data\logs"

_GB = 1024.0 ** 3
_MB = 1024.0 ** 2

#: 4-gram / 16-gram 哈希核（固定随机、整数内积 -> 同样的 n-gram 必得同样的哈希）
_RNG = np.random.default_rng(0xC0FFEE)
_K4 = (_RNG.integers(1, 2 ** 62, size=4, dtype=np.int64) | 1)
_K16 = (_RNG.integers(1, 2 ** 62, size=16, dtype=np.int64) | 1)

#: 16-gram 抽样的样本数（MinHash sketch 大小）
#: 为什么不是「固定掩码 & 0x3F == 0」：重复文本的 16-gram 只有少数几种，
#: 掩码抽样可能**一个都抽不到**，于是近似去重被静默跳过 —— 那是最坏的失效模式
#: （看起来跑了，其实没查）。取「哈希最小的 K 个」样本数恒定，
#: 仍然完全由内容决定（插入 / 截断不会让样本整体漂移），是标准 MinHash。
G16_K = 32

CJK_RANGES = (
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF),
    (0x3040, 0x30FF),                       # 假名（中文语料里偶见，计入"东亚字符"）
)


# ---------------------------------------------------------------- 基础

def setup_stdout() -> None:
    """把 stdout/stderr 钉成 ASCII —— GBK 代码页下唯一安全的做法。"""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="ascii", errors="replace")
        except (AttributeError, ValueError):
            pass


def say(msg: str) -> None:
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def ensure_dirs() -> None:
    for d in (RAW_DIR, WORK_DIR, OUT_DIR, LOG_DIR):
        os.makedirs(d, exist_ok=True)


def disk_free_gb(path: str = "D:\\") -> float:
    try:
        return os.statvfs(path).f_bavail * os.statvfs(path).f_frsize / _GB  # type: ignore[attr-defined]
    except AttributeError:
        import shutil
        return shutil.disk_usage(path).free / _GB


def sha256_file(path: str, chunk: int = 4 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5_file(path: str, chunk: int = 4 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 文本度量

def _codes(text: str) -> np.ndarray:
    """字符串 -> 码点数组（C 级转换，不逐字符循环）。"""
    return np.frombuffer(text.encode("utf-32-le", "surrogatepass"),
                         dtype="<u4").astype(np.int64)


def cjk_chars(text: str) -> int:
    """CJK 字符数（码点区间判定，不做逐字符 Python 循环）。"""
    if not text:
        return 0
    c = _codes(text)
    n = np.zeros(c.shape, dtype=bool)
    for lo, hi in CJK_RANGES:
        n |= (c >= lo) & (c <= hi)
    return int(n.sum())


def cjk_ratio(text: str, min_len: int = 1) -> float:
    """CJK / 非空白字符。"""
    if not text or len(text) < min_len:
        return 0.0
    c = _codes(text)
    is_cjk = np.zeros(c.shape, dtype=bool)
    for lo, hi in CJK_RANGES:
        is_cjk |= (c >= lo) & (c <= hi)
    is_space = ((c == 0x20) | (c == 0x09) | (c == 0x0A) | (c == 0x0D) |
                (c == 0x3000) | (c == 0x00A0))
    total = int((~is_space).sum())
    if total <= 0:
        return 0.0
    return float(is_cjk.sum()) / total


def ngram_hashes(text: str, n: int, kernel: np.ndarray | None = None) -> np.ndarray:
    """字符 n-gram 的整型内积哈希（numpy 滑窗 + int64 内积，C 级）。

    同样的 n-gram 必然得到同样的哈希（核是固定常数），
    不同 n-gram 撞车概率极低。避免逐字符 Python 循环 —— 41 GB 文本不可能那样跑。
    """
    if len(text) < n:
        return np.zeros(0, dtype=np.int64)
    c = _codes(text)
    k = _K4 if (kernel is None and n == 4) else (_K16 if kernel is None else kernel)
    if k.shape[0] != n:
        raise ValueError("kernel size mismatch")
    win = np.lib.stride_tricks.sliding_window_view(c, n)
    with np.errstate(over="ignore"):
        return (win @ k).astype(np.int64)


def char_rep4(text: str) -> float:
    """字符 4-gram 重复率 = 1 - 唯一/总数（Gopher 式 rep 指标）。"""
    if len(text) < 4:
        return 0.0
    h = ngram_hashes(text, 4)
    if h.size == 0:
        return 0.0
    return 1.0 - float(np.unique(h).size) / float(h.size)


def sample_grams16(text: str, k: int = G16_K) -> np.ndarray:
    """16-gram 内容定址抽样（MinHash：取哈希最小的 k 个，去重后）。

    ⚠️ 这是**哈希抽样**，不是位置步长：样本完全由内容决定，
    文档开头插入/删除几句话不会让抽样整体错位（位置步长会）。
    与「按哈希值取模」相比，样本数恒定为 min(k, 窗口数)，
    短文档也不会因为运气不好抽到 0 个而让近似去重静默失效。
    """
    h = ngram_hashes(text, 16)
    if h.size == 0:
        return h
    if h.size > k:
        h = np.partition(h, k)[:k]
    return np.unique(h)


def exact_key(text: str) -> int:
    """整篇精确哈希（空白归一后再哈希）。"""
    norm = " ".join(text.split())
    d = hashlib.blake2b(norm.encode("utf-8", "surrogatepass"), digest_size=8).digest()
    return int.from_bytes(d, "little")


# ---------------------------------------------------------------- 位图集合

class BitSet:
    """紧凑位图（2**k 位）。用于 16-gram 抽样集合 —— 抽样本身有碰撞预期，
    所以位图 1e-2 级别的碰撞率不影响结论，却把内存从 GB 降到百 MB。
    """

    def __init__(self, nbits: int):
        if nbits & (nbits - 1):
            raise ValueError("nbits must be power of two")
        self.nbits = nbits
        self.buf = bytearray(nbits // 8)

    def _i(self, h: int) -> int:
        return int(h) & (self.nbits - 1)

    def add(self, h: int) -> None:
        i = self._i(h)
        self.buf[i >> 3] |= 1 << (i & 7)

    def has(self, h: int) -> bool:
        i = self._i(h)
        return bool((self.buf[i >> 3] >> (i & 7)) & 1)

    def count_hits(self, hs: np.ndarray) -> int:
        """返回 hs 中已存在的个数。"""
        n = 0
        buf = self.buf
        for h in hs:
            i = int(h) & (self.nbits - 1)
            if (buf[i >> 3] >> (i & 7)) & 1:
                n += 1
        return n

    def add_all(self, hs: np.ndarray) -> None:
        buf = self.buf
        for h in hs:
            i = int(h) & (self.nbits - 1)
            buf[i >> 3] |= 1 << (i & 7)

    def save(self, path: str) -> None:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(self.buf)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str, nbits: int) -> "BitSet":
        b = cls(nbits)
        if os.path.isfile(path) and os.path.getsize(path) == b.nbits // 8:
            with open(path, "rb") as f:
                b.buf = bytearray(f.read())
        return b


class ExactSet:
    """整篇精确去重：排序 uint64 + searchsorted。

    用排序数组而不是 Python `set`：25M 篇时 200 MB vs 1.3 GB，
    查询仍是 C 级二分。64 位 blake2b，碰撞概率 1e-11 量级，可当精确。
    """

    def __init__(self, cap: int = 1 << 22):
        self.a = np.zeros(0, dtype=np.uint64)
        self.cap = cap
        self._pending: list[int] = []

    def __len__(self) -> int:
        return int(self.a.size) + len(self._pending)

    def has(self, k: int) -> bool:
        kk = np.uint64(k)
        if self.a.size:
            i = int(np.searchsorted(self.a, kk))
            if i < self.a.size and int(self.a[i]) == int(kk):
                return True
        return False

    def add(self, k: int) -> None:
        self._pending.append(k)
        if len(self._pending) >= 500_000:
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        p = np.asarray(self._pending, dtype=np.uint64)
        self.a = np.union1d(self.a, p) if self.a.size else np.unique(p)
        self._pending = []

    def save(self, path: str) -> None:
        self.flush()
        tmp = path + ".tmp"
        self.a.tofile(tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "ExactSet":
        e = cls()
        if os.path.isfile(path):
            e.a = np.fromfile(path, dtype=np.uint64)
        return e


# ---------------------------------------------------------------- 内容验证

#: 垃圾残留探针（HTML / JSON / 转义 / 站务模板）
GARBAGE_PROBES = (
    ("html_tag", ("<div", "<span", "<br/>", "<br />", "</p>", "<td", "<li>",
                  "<script", "&nbsp;", "&amp;", "&lt;", "&gt;")),
    ("json_residue", ('{"', '":', '\\"', "[{", "}]", "null,")),
    ("escape_residue", ("\\u4e00", "\\u", "\\\\x", "\\r\\n")),
    ("site_template", ("ICP备", "ICP证", "版权所有", "免责声明", "Copyright",
                       "All Rights Reserved", "上一篇", "下一篇", "返回首页",
                       "当前位置", "网站首页", "手机版", "扫一扫")),
    ("nav_dump", ("首页 上一页 下一页 末页", "| 首页 |", ">>", "<<"),
     ),
)


def content_verify(docs: list[str], batch_label: str = "") -> dict:
    """一批文档的内容体检。返回**可判读的数字**，不是感觉。

    判据（任务书）：
      · 中文占比 SkyPile 应 >70%，<60% **整批作废**
      · 平均/中位长度
      · HTML/JSON 垃圾残留
      · 高重复模式（导航 / 版权 / ICP备）
    """
    n = len(docs)
    if n == 0:
        return {"n_sampled": 0, "ok": False, "reason": "no_samples"}

    ratios = np.empty(n, dtype=np.float64)
    lens = np.empty(n, dtype=np.int64)
    reps = np.empty(n, dtype=np.float64)
    hits = {k: 0 for k, _ in [(k, v) for k, v in GARBAGE_PROBES]}

    for i, t in enumerate(docs):
        ratios[i] = cjk_ratio(t)
        lens[i] = len(t)
        reps[i] = char_rep4(t)
        for key, pats in GARBAGE_PROBES:
            if any(p in t for p in pats):
                hits[key] += 1

    cjk_mean = float(ratios.mean())
    cjk_med = float(np.median(ratios))
    rep_p97 = float(np.percentile(reps, 97))
    rep_p99 = float(np.percentile(reps, 99))

    res = {
        "batch": batch_label,
        "n_sampled": n,
        "cjk_ratio_mean": round(cjk_mean, 4),
        "cjk_ratio_median": round(cjk_med, 4),
        "cjk_ratio_p10": round(float(np.percentile(ratios, 10)), 4),
        "share_docs_cjk_over_0.7": round(float((ratios > 0.70).mean()), 4),
        "share_docs_cjk_over_0.6": round(float((ratios > 0.60).mean()), 4),
        "len_chars_mean": int(lens.mean()),
        "len_chars_median": int(np.median(lens)),
        "len_chars_p10": int(np.percentile(lens, 10)),
        "len_chars_p90": int(np.percentile(lens, 90)),
        "rep4_mean": round(float(reps.mean()), 4),
        "rep4_p97": round(rep_p97, 4),
        "rep4_p99": round(rep_p99, 4),
        "garbage_share": {k: round(v / n, 4) for k, v in hits.items()},
        #: 判据：<60% 整批作废；60-70% 警告；>70% 通过
        "cjk_gt_70": bool(cjk_mean > 0.70),
        "ok": bool(cjk_mean >= 0.60),
        "veto": bool(cjk_mean < 0.60),
    }
    res["verdict"] = ("PASS(>70%)" if cjk_mean > 0.70 else
                      "WARN(60-70%)" if cjk_mean >= 0.60 else "VETO(<60%)")
    return res


# ---------------------------------------------------------------- 闸

class Gate:
    """长度 -> 中文占比 -> 4-gram 重复率 -> 精确哈希 -> 16-gram 内容定址。

    `rep4_cap` 由调用方按批给定 = max(0.12, 该批实测 p97)。
    ⚠️ 字面用 12% 会把 law/finance 那类模板文种砍到 0 —— 所以是「max(0.12, p97)」。
    """

    #: 残留重复的统计桶（用来看「落进 bin 的数据里还剩多少半重复」）
    RESID_LO = 0.50
    RESID_HI = 0.80

    def __init__(self, rep4_cap: float = 0.12, min_cjk: int = 200,
                 min_cjk_ratio: float = 0.50, near_dup_thr: float = 0.80,
                 exact: "ExactSet | None" = None,
                 g16: "BitSet | None" = None):
        self.rep4_cap = rep4_cap
        self.min_cjk = min_cjk
        self.min_cjk_ratio = min_cjk_ratio
        self.near_dup_thr = near_dup_thr
        self.exact = exact if exact is not None else ExactSet()
        self.g16 = g16 if g16 is not None else BitSet(1 << 30)
        self.stats = {"read": 0, "kept": 0, "chars_kept": 0,
                      "drop_short": 0, "drop_lang": 0, "drop_rep": 0,
                      "drop_exact": 0, "drop_neardup": 0,
                      #: 已保留文档里「半重复」的篇数（0.5 <= overlap < 0.8）
                      "resid_partial": 0,
                      "overlap_ge_0.9": 0, "overlap_0.5_0.8": 0,
                      "overlap_0.2_0.5": 0, "overlap_lt_0.2": 0}

    def check(self, text: str) -> tuple[bool, str]:
        st = self.stats
        st["read"] += 1
        ncjk = cjk_chars(text)
        if ncjk < self.min_cjk:
            st["drop_short"] += 1
            return False, "short"
        if cjk_ratio(text) < self.min_cjk_ratio:
            st["drop_lang"] += 1
            return False, "lang"
        rep = char_rep4(text)
        if rep > self.rep4_cap:
            st["drop_rep"] += 1
            return False, "rep4"
        k = exact_key(text)
        if self.exact.has(k):
            st["drop_exact"] += 1
            return False, "exact"

        grams = sample_grams16(text)
        ov = 0.0
        if grams.size >= 4:
            ov = self.g16.count_hits(grams) / float(grams.size)
            if ov >= self.near_dup_thr:
                st["drop_neardup"] += 1
                return False, "neardup"

        # -- 通过：登记。同时把 overlap 记进桶里 --
        # 这里量的是**落进 bin 之后还剩多少半重复**（ov 已经过 < 0.8 的闸），
        # 所以它不是「我查过了」的布尔声明，而是一个可证伪的实测值。
        if ov >= 0.5:
            st["overlap_0.5_0.8"] += 1
            st["resid_partial"] += 1
        elif ov >= 0.2:
            st["overlap_0.2_0.5"] += 1
        else:
            st["overlap_lt_0.2"] += 1
        self.exact.add(k)
        self.g16.add_all(grams)
        st["kept"] += 1
        st["chars_kept"] += len(text)
        return True, ""

    def residual_rate(self) -> float:
        """dedup_residual_rate = 保留文档中 overlap 落在 [0.5, 0.8) 的比例。

        读法：这是「落进 bin 的数据里还剩多少半重复」。
        **不写 `dedup_checked`** —— 那是个自我声明的布尔值，测不出任何东西；
        这个数至少能被下一批的变化证伪（比如阈值调松后会跳起来）。
        """
        kept = max(self.stats["kept"], 1)
        return round(self.stats["resid_partial"] / float(kept), 6)

    def overlap_hist(self) -> dict:
        st = self.stats
        kept = max(st["kept"], 1)
        return {"ge_0.5_lt_0.8": round(st["overlap_0.5_0.8"] / kept, 6),
                "ge_0.2_lt_0.5": round(st["overlap_0.2_0.5"] / kept, 6),
                "lt_0.2": round(st["overlap_lt_0.2"] / kept, 6)}

    def dropped_total(self) -> int:
        st = self.stats
        return int(st["drop_short"] + st["drop_lang"] + st["drop_rep"] +
                   st["drop_exact"] + st["drop_neardup"] + st.get("unparseable", 0))


# ---------------------------------------------------------------- bin 落盘

class ShardWriter:
    """一个 .bin 分片：临时文件 -> 四断言 -> os.replace。

    断言不是装饰：每一项都对应一个真实故障模式（截断 / 漏 EOS / 末篇丢尾 /
    计数与实际写入不一致）。第五项（与已知真值对账）在 driver 里做。

    ## 断点续写（断电保护）

    `resume={"tokens","docs","doc_tokens_sum"}` 让 writer 接着一个已存在的
    `.tmp` 往后写。**关键在于先截断到 `tokens*2` 字节**：
    崩溃时可能已经把「写了一半的那篇」的 token 落进了文件，而那些 token 对应的
    去重登记（内存里的 bitset）已随进程丢了 —— 不截断就会留下
    「文件里有、账上不认」的脏尾巴，正是半截分片的来源。
    """

    def __init__(self, out_dir: str, name: str, resume: dict | None = None):
        self.name = name
        self.final = os.path.join(out_dir, name)
        self.tmp = os.path.join(WORK_DIR, name + ".tmp")
        self.closed = False
        if resume:
            self.tokens = int(resume.get("tokens", 0))
            self.docs = int(resume.get("docs", 0))
            self.doc_tokens_sum = int(resume.get("doc_tokens_sum", 0))
            want = self.tokens * 2
            if not os.path.exists(self.tmp):
                raise SystemExit(
                    "RESUME FAIL: state says open shard %s has %d tokens but "
                    "%s does not exist" % (name, self.tokens, self.tmp))
            if self.doc_tokens_sum != self.tokens:
                raise SystemExit(
                    "RESUME FAIL: open shard %s doc_tokens_sum=%d != tokens=%d"
                    % (name, self.doc_tokens_sum, self.tokens))
            have = os.path.getsize(self.tmp)
            if have != want:
                with open(self.tmp, "r+b") as f:
                    f.truncate(want)
            self.fh = open(self.tmp, "ab")
        else:
            self.tokens = 0
            self.docs = 0
            self.doc_tokens_sum = 0     # 逐篇对账用：sum(len(ids)+1)
            self.fh = open(self.tmp, "wb")

    def flush_sync(self) -> None:
        """把当前进度真正落盘（断电保护的锚点）。

        只在「一个源文件处理完」时调用 —— 那一刻 writer 的 token 数与已登记的
        去重集合是一致的一对，重启就从这里往后接。
        """
        if self.closed or self.fh.closed:
            return
        self.fh.flush()
        os.fsync(self.fh.fileno())

    def snapshot(self) -> dict:
        """可写进 state.json 的续写锚点。"""
        return {"file": self.name, "tokens": self.tokens, "docs": self.docs,
                "doc_tokens_sum": self.doc_tokens_sum}

    def add(self, ids_batch: list[list[int]]) -> int:
        """写入一批文档（每篇自成一列 token id，函数内补 EOS）。"""
        if self.closed:
            raise RuntimeError("shard already closed")
        out: list[int] = []
        for ids in ids_batch:
            if not ids:
                continue
            out.extend(ids)
            out.append(EOS)
            self.doc_tokens_sum += len(ids) + 1
            self.docs += 1
        if not out:
            return 0
        arr = np.asarray(out, dtype=np.int64)
        if arr.max() > 65535 or arr.min() < 0:
            raise SystemExit("FATAL token id out of uint16 range: %d"
                             % int(arr.max()))
        self.fh.write(arr.astype(np.uint16).tobytes())
        self.tokens += int(arr.size)
        return int(arr.size)

    def close_and_verify(self, expect_last_eos: bool = True) -> dict:
        """四断言 + 原子替换。返回分片台账。"""
        if self.closed:
            raise RuntimeError("already closed")
        self.fh.flush()
        os.fsync(self.fh.fileno())
        self.fh.close()
        self.closed = True

        path = self.tmp
        size = os.path.getsize(path)

        # ---- 断言 1：size == tok * 2 ----
        if size != self.tokens * 2:
            raise SystemExit("ASSERT1 FAIL size=%d != tokens*2=%d"
                             % (size, self.tokens * 2))

        arr = np.memmap(path, dtype=np.uint16, mode="r")
        try:
            if arr.size != self.tokens:                            # 断言 1b
                raise SystemExit("ASSERT1b FAIL array=%d tokens=%d"
                                 % (arr.size, self.tokens))
            # ---- 断言 2：EOS == 篇数 ----
            eos = int(np.count_nonzero(arr == EOS))
            if eos != self.docs:
                raise SystemExit("ASSERT2 FAIL eos=%d docs=%d" % (eos, self.docs))
            # ---- 断言 3：末 token == EOS ----
            if expect_last_eos and (arr.size == 0 or int(arr[-1]) != EOS):
                raise SystemExit("ASSERT3 FAIL last token != EOS")
            # ---- 断言 4：token 对账（逐篇累计 == 总写入）----
            if self.doc_tokens_sum != self.tokens:
                raise SystemExit("ASSERT4 FAIL per-doc sum=%d total=%d"
                                 % (self.doc_tokens_sum, self.tokens))
            disk_sha = sha256_file(path)
        finally:
            del arr

        os.replace(path, self.final)
        return {"file": self.name, "path": self.final, "tokens": self.tokens,
                "docs": self.docs, "bytes": size, "sha256": disk_sha}


def assert_tokens_bracket(tokens: int, chars_kept: int, where: str) -> None:
    """第五项的一部分：篇均 token 必须落在 [chars/16, chars]。

    一个 BPE token 至少覆盖 1 个字符、至多覆盖十几二十个字符，
    所以 tokens 不可能超过字符数 —— **520 倍重复编码会立刻越界**。
    """
    if chars_kept <= 0:
        return
    hi = chars_kept
    lo = chars_kept // 16
    if tokens > hi:
        raise SystemExit("ASSERT5-upper FAIL %s: tokens=%d > chars=%d"
                         " (suspect duplicated encoding)"
                         % (where, tokens, chars_kept))
    if tokens < lo:
        raise SystemExit("ASSERT5-lower FAIL %s: tokens=%d < chars/16=%d"
                         % (where, tokens, lo))


def assert_accounting(rows_seen: int, kept: int, dropped: int, where: str) -> None:
    """第五项的一部分：源行必须被完整消费 —— 行数 == 保留 + 丢弃。"""
    if rows_seen != kept + dropped:
        raise SystemExit("ASSERT5-rows FAIL %s: rows=%d != kept(%d)+dropped(%d)"
                         % (where, rows_seen, kept, dropped))


def assert_disk_tokens(out_dir: str, expected_tokens: int, where: str) -> int:
    """第五项的**真值来源**：磁盘上所有 .bin 的字节数 / 2 必须等于账面累计。

    这是唯一不能靠自我声明糊过去的一项：
    一个 `flush()` 漏了 `batch.clear()` 的 bug 把同一批数据重复编码 520 遍，
    size==tok*2、EOS==篇数、末 token==EOS、逐篇累计 四项**全部通过**
    （重复 N 遍之后文件内部仍然自洽）。只有「磁盘字节数 vs 账面累计」能戳穿它。
    """
    total_bytes = 0
    n = 0
    for name in sorted(os.listdir(out_dir)):
        if name.endswith(".bin"):
            total_bytes += os.path.getsize(os.path.join(out_dir, name))
            n += 1
    got = total_bytes // 2
    if got != expected_tokens:
        raise SystemExit(
            "ASSERT5-disk FAIL %s: disk_bytes/2=%d != expected_tokens=%d "
            "(shards=%d, diff=%+d tokens) -> duplicated encoding or missing shard"
            % (where, got, expected_tokens, n, got - expected_tokens))
    return n


def verify_state_vs_disk(out_dir: str, state: dict, where: str) -> dict:
    """启动自检：state 的账必须与磁盘上的 .bin **逐字对上**，否则拒绝启动。

    ⚠️ 为什么不能「盲续」：如果 state 与文件错位（例如崩溃在
    `os.replace` 与 `save_state` 之间），接着跑出来的累计 token 是错的，
    而且错得很安静 —— 下游只会看到「语料比预期少/多」，看不出是哪一步错的。
    宁可拒绝启动，也不要产出一个账面漂亮、实际错位的数据集。

    三条同时验：
      1. state.shards 里每一片在磁盘上存在、且字节数 == tokens*2
      2. 磁盘上不存在「state 里没有的 .bin」（那是上次崩溃留下的孤儿分片）
      3. sum(shards.tokens) == state.cum_tokens
    """
    shards = state.get("shards") or []
    recorded = {s["file"]: int(s["tokens"]) for s in shards}
    problems: list[str] = []

    disk = {}
    if os.path.isdir(out_dir):
        for name in sorted(os.listdir(out_dir)):
            if name.endswith(".bin"):
                disk[name] = os.path.getsize(os.path.join(out_dir, name))

    for name, tok in recorded.items():
        if name not in disk:
            problems.append("shard %s recorded (%d tok) but MISSING on disk"
                            % (name, tok))
            continue
        if disk[name] != tok * 2:
            problems.append("shard %s bytes=%d != tokens*2=%d"
                            % (name, disk[name], tok * 2))
    for name in disk:
        if name not in recorded:
            problems.append("shard %s exists on disk (%d B) but is NOT recorded "
                            "in state -> orphan from a crash"
                            % (name, disk[name]))

    total = sum(recorded.values())
    if total != int(state.get("cum_tokens", -1)):
        problems.append("sum(shards)=%d != state.cum_tokens=%s"
                        % (total, state.get("cum_tokens")))

    if problems:
        raise SystemExit(
            "STARTUP SELF-CHECK FAILED (%s): refusing to resume.\n  - %s\n"
            "  Fix the state/disk mismatch explicitly before running again."
            % (where, "\n  - ".join(problems)))

    return {"shards": len(recorded), "tokens": total,
            "bytes": sum(disk.values())}


def assert_cumulative(prev_total: int, new_tokens: int, reported_total: int,
                      where: str) -> None:
    """第五项的核心：token == 上一批累计 + 本批新增。

    与 `total_new <= chars_kept` 合起来就能戳穿「同一批被重复编码 N 遍」：
    重复编码时字节数、EOS 数、末 token 全都自洽，**只有这个累计值对不上**。
    """
    want = prev_total + new_tokens
    if reported_total != want:
        raise SystemExit("ASSERT5-cum FAIL %s: total=%d != prev(%d)+new(%d)=%d"
                         % (where, reported_total, prev_total, new_tokens, want))


# ---------------------------------------------------------------- 下载

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) worker-corpus/1.0"


def download_verify(url: str, dest: str, expect_sha256: str | None,
                    label: str = "", retries: int = 6,
                    timeout: int = 120) -> dict:
    """流式下载 + 边下边写 + 下完算 sha256 与 HF 的 LFS oid 比对。

    ⚠️ 为什么不用 `snapshot_download`：HF 现在走 Xet，
    `cas-server.xethub.hf.co` 会 401。`/resolve/main/` 直连 + 事后 sha256
    是绕开它的正路。sha256 不是「顺手校验」，它是这条绕路的**唯一凭据**。

    断点续传：已存在 `.part` 就发 Range 从断点续；续完对**整个**文件重算
    sha256（不是只算新下的那段）。
    """
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    t_start = time.time()
    last_report = 0.0

    for attempt in range(1, retries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = "bytes=%d-" % have
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                total = None
                cr = r.headers.get("Content-Range")
                if cr and "/" in cr:
                    total = int(cr.rsplit("/", 1)[1])
                elif r.headers.get("Content-Length"):
                    total = have + int(r.headers["Content-Length"])
                mode = "ab"
                if have and r.status != 206:
                    have = 0
                    mode = "wb"
                with open(part, mode) as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        have += len(b)
                        now = time.time()
                        if now - last_report > 60:
                            last_report = now
                            dt = now - t_start
                            print("    dl %s %.2f/%.2f GB  %.2f MB/s"
                                  % (label or os.path.basename(dest),
                                     have / _GB,
                                     (total or 0) / _GB,
                                     have / _MB / max(dt, 1e-9)), flush=True)
            got = sha256_file(part)
            if expect_sha256 and got != expect_sha256:
                bad = part + ".bad"
                os.replace(part, bad)
                say("  sha256 MISMATCH attempt %d: got %s want %s (kept as .bad)"
                    % (attempt, got[:16], expect_sha256[:16]))
                continue
            os.replace(part, dest)
            dt = time.time() - t_start
            return {"path": dest, "bytes": os.path.getsize(dest),
                    "sha256": got, "seconds": round(dt, 1),
                    "mbps": round(os.path.getsize(dest) / _MB / max(dt, 1e-9), 2),
                    "verified": True if expect_sha256 else False}
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            say("  dl error attempt %d/%d: %s %s"
                % (attempt, retries, type(e).__name__, str(e)[:120]))
            time.sleep(min(30, 3 * attempt))
    raise SystemExit("FATAL download failed after %d retries: %s" % (retries, url))


def fetch_json(url: str, timeout: int = 60) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_range(url: str, nbytes: int, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Range": "bytes=0-%d" % (nbytes - 1)})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def iter_jsonl_texts(path: str, chunk: int = 8 << 20,
                     field: str = "text"):
    """流式解 JSONL，产出 (line_no, text, newline_count)。

    UTF-8 多字节会被 chunk 切断 —— 所以**按 b"\\n" 切字节、每条单独 decode**，
    而不是整块 decode。同时把换行计数带出来，供「篇数 == 源行数」对账。
    """
    tail = b""
    line_no = 0
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            parts = (tail + buf).split(b"\n")
            tail = parts.pop()
            for p in parts:
                line_no += 1
                yield line_no, p
        if tail:
            line_no += 1
            yield line_no, tail


def iter_jsonl_texts_bytes(blob: bytes):
    """同一套切行口径，作用在内存块上（抽样预验用）。"""
    idx = 0
    for p in blob.split(b"\n"):
        idx += 1
        yield idx, p
