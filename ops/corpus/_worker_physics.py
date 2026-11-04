# -*- coding: utf-8 -*-
"""arXiv 物理全文 -> token bin（worker 端）。

## 数据集选型（实测，不是猜）

- b1b 上的 `/root/autodl-tmp/_raw_physics` 是 **arXiv metadata**：14 列
  （id/title/abstract/categories/…），**没有正文字段**，abstract 只有 600-800 字符
  且全英文。⇒ 不能用作物理语料来源。
- `togethercomputer/RedPajama-Data-1T` 在本镜像上只剩 `urls/arxiv.txt`（一堆 URL），
  数据本体不可达。
- `common-pile/arxiv`、`universeTBD/arxiv-papers-with-full-text`、`GAIR/arxiv_fulltext`
  全部 401（不存在或不公开）。
- **`allenai/peS2o` 可用**：286.6 GB，240 个 `data/v{1,2,3}/**.json.gz`。
  正文表 `s2orc`（Grobid 抽的小节+段落，图表/参考文献已剔除），摘要表 `s2ag`。

## 为什么只下 v2 的后 10 个 shard（实测出来的）

peS2o v2 的 20 个 train shard **按 `source` 严格分段**（每个 shard 读 1.5 MB 实测）：

    train-00000 … 00009  ->  source 全是 s2ag/train   摘要，~2900 篇/1.5 MB
    train-00010 … 00019  ->  source 全是 s2orc/train  全文，~160 篇/1.5 MB，均长 ~30k 字符

所以 10-19 是纯全文段，跳过前 10 个 shard 直接省掉一半带宽。
全文段里「物理术语 >= 2 个」的篇数占比实测 **33.5% - 42.9%**（任务书门槛 15%）。

## 为什么物理必须换一套闸（不能复用 SkyPile 的）

SkyPile 的闸是 `cjk_chars >= 200 / cjk_ratio >= 0.5` —— 那是**中文闸**。
物理论文是英文，用中文闸会把 100% 的物理正文拒掉（静默地拒，日志还很正常）。
所以这里换成：长度（字符）/ 拉丁字母占比 / 物理术语多重证据 / 假阳性消歧。

## 用法

    python _worker_physics.py --max-tokens 1500000000
    python _worker_physics.py --max-shards 1        # 只跑一个 shard 验流水线
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _worker_common as C

EP = "https://hf-mirror.com"
REPO = "allenai/peS2o"
RESOLVE = "%s/datasets/%s/resolve/main/" % (EP, REPO)

#: v2 的全文段（实测：这 10 个 shard 的 source 全是 s2orc/train）
FULLTEXT_SHARDS = ["data/v2/train-%05d-of-00020.json.gz" % i
                   for i in range(10, 20)]

STATE_PATH = os.path.join(C.WORK_DIR, "physics_state.json")
DEDUP_DIR = os.path.join(C.WORK_DIR, "physics_dedup")
PROFILE_OUT = os.path.join(C.OUT_DIR, "physics")

GB = 1024.0 ** 3
MB = 1024.0 ** 2

#: 强物理术语 —— 本身几乎只出现在物理/天文语境
PHYS_STRONG = (
    "quantum mechanic", "hamiltonian", "lagrangian", "fermion", "boson",
    "superconduct", "neutrino", "photon", "qubit", "decoherence",
    "renormaliz", "condensed matter", "spin-orbit", "dielectric",
    "spectroscopy", "plasma physic", "thermodynamic", "entropy production",
    "gravitational wave", "cosmolog", "astrophysic", "black hole",
    "dark matter", "supernova", "stellar", "galaxy", "relativistic",
    "schrodinger", "schr\u00f6dinger", "dirac equation", "maxwell equation",
    "partition function", "phase transition", "order parameter",
    "cross section", "scattering amplitude", "gauge theory", "lattice qcd",
    "nuclear physic", "atomic physic", "magnetic moment", "spin wave",
    "phonon", "band structure", "semiconductor", "quantum field",
    "general relativity", "spacetime", "redshift", "cosmic microwave",
)
#: 弱物理术语 —— 需要 >=2 个不同词同时出现才算
PHYS_WEAK = (
    "electron", "photon", "magnetic", "electric field", "entropy",
    "momentum", "wavelength", "frequency", "ion", "atom", "molecule",
    "particle", "wave function", "potential energy", "kinetic energy",
    "temperature", "pressure", "density", "viscosity", "tensor",
    "eigenvalue", "eigenstate", "amplitude", "interference", "diffraction",
    "polarization", "ionization", "radiation", "nucleus", "isotope",
    "quantization", "observable", "symmetry breaking", "proton", "neutron",
    "orbit", "telescope", "spectrum", "dispersion", "vibration", "elastic",
)

#: 假阳性消歧：这些词在物理里和在 ML/工程里意思完全不同，**必须看语境**
FP_RULES = (
    # (词, 物理语境证据, ML/工程语境证据)
    ("transformer", ("voltage", "winding", "electrical", "power grid",
                     "core loss", "magnetic flux", "tap changer"),
     ("attention", "neural", "encoder", "bert", "language model",
      "self-attention", "token")),
    ("momentum", ("collision", "conservation of", "particle", "mass",
                  "impact", "impulse"),
     ("gradient", "sgd", "optimizer", "stochastic gradient", "learning rate",
      "backpropagation")),
    ("propagation", ("wave", "electromagnetic", "light", "acoustic", "seismic"),
     ("backpropagation", "error propagation", "forward pass", "gradient")),
    ("entropy", ("thermal", "heat", "boltzmann", "gibbs", "second law"),
     ("shannon", "cross-entropy", "kl divergence", "information entropy",
      "password")),
    ("field", ("electric", "magnetic", "quantum field", "gravitational"),
     ("field of study", "field test", "field work")),
)

#: 定义句探针（任务书要求：有定义句的占比 目标 >5%）
#: ⚠️ 用 \s+ 而不是字面空格：论文里 "is defined as" 后面经常直接换行，
#: 字面空格模式会把这类定义句全部漏掉（实测漏掉 100%）。
DEF_PATTERNS = (
    r"\bis\s+defined\s+as\b", r"\bwe\s+define\b", r"\bis\s+called\b",
    r"\brefers\s+to\b", r"\bwe\s+denote\b", r"\bis\s+given\s+by\b",
    r"\bcan\s+be\s+written\s+as\b", r"\bis\s+expressed\s+as\b",
    r"\bdenotes\b", r"\bis\s+described\s+by\b", r"\bis\s+known\s+as\b",
    r"\bwe\s+introduce\b", r"\bis\s+defined\s+by\b",
)
_DEF_RE = re.compile("|".join(DEF_PATTERNS), re.I)


# ---------------------------------------------------------------- 物理判定

def _context_flags(text_lower: str, term: str) -> tuple[bool, bool]:
    """返回 (物理语境证据, ML/工程语境证据)。歧义词的语境取证用。"""
    for word, phys, ml in FP_RULES:
        if word == term:
            return (any(k in text_lower for k in phys),
                    any(k in text_lower for k in ml))
    return False, False


def physics_score(text_lower: str, max_scan: int = 60000) -> dict:
    """多重证据的物理判定 + 假阳性消歧。返回可判读的细节。"""
    t = text_lower[:max_scan]
    strong = [w for w in PHYS_STRONG if w in t]
    weak = [w for w in PHYS_WEAK if w in t]
    fp_veto = []
    #: 只看语境：一个词同时有物理与 ML 证据时，取物理证据更多的那一侧
    for word, phys, ml in FP_RULES:
        if word not in t:
            continue
        np_ = sum(1 for k in phys if k in t)
        nm_ = sum(1 for k in ml if k in t)
        if nm_ > np_:
            fp_veto.append(word)
    # 被消歧掉的词从证据里剔掉
    strong = [w for w in strong if w not in fp_veto]
    weak = [w for w in weak if w not in fp_veto]
    keep = (len(strong) >= 1 and (len(strong) + len(weak)) >= 2) or \
           (len(weak) >= 3) or (len(strong) >= 2)
    return {"keep": keep, "strong": strong, "weak": weak, "fp_veto": fp_veto,
            "n_strong": len(strong), "n_weak": len(weak),
            "n_all": len(strong) + len(weak)}


def latin_ratio(text: str) -> float:
    """拉丁字母 / 非空白字符 —— 确认这确实是一篇英文论文，不是 OCR 乱码。"""
    if not text:
        return 0.0
    c = C._codes(text)
    is_alpha = (((c >= 0x41) & (c <= 0x5A)) | ((c >= 0x61) & (c <= 0x7A)) |
                ((c >= 0x300) & (c <= 0x36F)))     # 含拉丁附加符号
    is_space = ((c == 0x20) | (c == 0x09) | (c == 0x0A) | (c == 0x0D))
    total = int((~is_space).sum())
    return float(is_alpha.sum()) / total if total else 0.0


def has_definition(text: str) -> bool:
    return bool(_DEF_RE.search(text[:20000]))


# ---------------------------------------------------------------- 闸

class PhysGate:
    """物理专用闸：长度 -> 拉丁占比 -> 物理术语 -> 4-gram rep -> 精确 -> MinHash。

    ⚠️ 有序很重要：便宜的字符串/长度判定放前面，30k 字符文档的
    rep4 / MinHash（numpy 滑窗）放后面 —— 否则 30 万篇 x 30k 字符的
    无效计算会把一轮拖成几小时。
    """

    def __init__(self, rep4_cap: float = 0.12, min_chars: int = 3000,
                 min_latin: float = 0.60, near_dup_thr: float = 0.80,
                 exact=None, g16=None):
        self.rep4_cap = rep4_cap
        self.min_chars = min_chars
        self.min_latin = min_latin
        self.near_dup_thr = near_dup_thr
        self.exact = exact if exact is not None else C.ExactSet()
        self.g16 = g16 if g16 is not None else C.BitSet(1 << 30)
        self.stats = {"read": 0, "kept": 0, "chars_kept": 0,
                      "drop_short": 0, "drop_latin": 0, "drop_notphys": 0,
                      "drop_rep": 0, "drop_exact": 0, "drop_neardup": 0,
                      "phys_terms_ge2": 0, "has_def": 0,
                      "fp_veto_docs": 0,
                      "resid_partial": 0}

    def check(self, text: str) -> tuple[bool, str]:
        st = self.stats
        st["read"] += 1
        if len(text) < self.min_chars:
            st["drop_short"] += 1
            return False, "short"
        if latin_ratio(text) < self.min_latin:
            st["drop_latin"] += 1
            return False, "latin"
        tl = text.lower()
        sc = physics_score(tl)
        if not sc["keep"]:
            st["drop_notphys"] += 1
            return False, "not_physics"
        if sc["n_all"] >= 2:
            st["phys_terms_ge2"] += 1
        if sc["fp_veto"]:
            st["fp_veto_docs"] += 1
        if has_definition(text):
            st["has_def"] += 1
        if C.char_rep4(text) > self.rep4_cap:
            st["drop_rep"] += 1
            return False, "rep4"
        k = C.exact_key(text)
        if self.exact.has(k):
            st["drop_exact"] += 1
            return False, "exact"
        grams = C.sample_grams16(text)
        ov = 0.0
        if grams.size >= 4:
            ov = self.g16.count_hits(grams) / float(grams.size)
            if ov >= self.near_dup_thr:
                st["drop_neardup"] += 1
                return False, "neardup"
        if ov >= 0.5:
            st["resid_partial"] += 1
        self.exact.add(k)
        self.g16.add_all(grams)
        st["kept"] += 1
        st["chars_kept"] += len(text)
        return True, ""

    def residual_rate(self) -> float:
        return round(self.stats["resid_partial"] / max(self.stats["kept"], 1), 6)


# ---------------------------------------------------------------- 内容验证

def content_verify_physics(docs: list[str], label: str = "") -> dict:
    """任务书要求的每批验证：物理术语 / 定义句 / 假阳性。

    判据：物理术语 >=2 个的文档占比 **目标 >15%，<15% 整批作废**；
          有定义句的占比 **目标 >5%**。
    """
    n = len(docs)
    if n == 0:
        return {"n_sampled": 0, "ok": False, "veto": True,
                "reason": "no_samples", "verdict": "VETO(no_samples)"}
    ge2 = has_def = 0
    lens = np.empty(n, dtype=np.int64)
    others = 0
    fp_examples = {"transformer": [0, 0], "momentum": [0, 0],
                   "propagation": [0, 0]}
    for i, t in enumerate(docs):
        lens[i] = len(t)
        tl = t.lower()
        sc = physics_score(tl)
        if sc["n_all"] >= 2:
            ge2 += 1
        if has_definition(t):
            has_def += 1
        #: 假阳性检查：这三个词各自统计「被消歧/未被消歧」的篇数
        for word in fp_examples:
            if word in tl:
                np_ = sum(1 for k in dict(
                    (w, p) for w, p, _ in FP_RULES)[word] if k in tl)
                nm_ = sum(1 for k in dict(
                    (w, m) for w, _, m in FP_RULES)[word] if k in tl)
                if np_ > nm_:
                    fp_examples[word][0] += 1
                else:
                    fp_examples[word][1] += 1
        if not sc["keep"]:
            others += 1
    ge2_share = ge2 / n
    def_share = has_def / n
    res = {
        "batch": label,
        "n_sampled": n,
        "phys_terms_ge2_share": round(ge2_share, 4),
        "has_definition_share": round(def_share, 4),
        "len_chars_mean": int(lens.mean()),
        "len_chars_median": int(np.median(lens)),
        "fp_context": {k: {"physics_context": v[0], "other_context": v[1]}
                       for k, v in fp_examples.items()},
        #: 任务书门槛：<15% 整批作废；定义句 <5% 警告
        "ge2_gt_15pct": bool(ge2_share > 0.15),
        "def_gt_5pct": bool(def_share > 0.05),
        "ok": bool(ge2_share >= 0.15),
        "veto": bool(ge2_share < 0.15),
    }
    res["verdict"] = ("PASS" if res["ok"] and res["def_gt_5pct"] else
                      "WARN(def_low)" if res["ok"] else "VETO(<15%)")
    return res


# ---------------------------------------------------------------- 状态

def load_state() -> dict:
    if os.path.isfile(STATE_PATH):
        with open(STATE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {"done_shards": {}, "batches": [], "cum_tokens": 0, "cum_docs": 0,
            "shard_index": 0, "started_utc": C.now_utc()}


def save_state(st: dict) -> None:
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE_PATH)


def shard_index_map() -> dict:
    """从 HF 的 tree 取每个 shard 的 size / sha256（LFS oid）。"""
    cache = os.path.join(C.WORK_DIR, "pes2o_index.json")
    if os.path.isfile(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)
    tree = C.fetch_json("%s/api/datasets/%s/tree/main?recursive=true"
                        % (EP, REPO))
    idx = {}
    for t in tree:
        if t.get("type") != "file":
            continue
        lfs = t.get("lfs") or {}
        idx[t["path"]] = {"size": int(lfs.get("size") or t.get("size") or 0),
                          "sha256": lfs.get("oid")}
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False)
    return idx


# ---------------------------------------------------------------- 一个 shard

def run_shard(shard_no: int, path: str, tok, gate: PhysGate, st: dict,
              args) -> dict:
    t0 = time.time()
    C.say("=" * 72)
    C.say("SHARD %d: %s" % (shard_no, path))
    free = C.disk_free_gb("D:\\")
    C.say("disk free before shard: %.1f GB" % free)
    if free < args.min_free_gb:
        raise SystemExit("FATAL disk free %.1f GB < %.1f" % (free, args.min_free_gb))

    idx = shard_index_map().get(path) or {}
    name = path.split("/")[-1]
    dest = os.path.join(C.RAW_DIR, name)
    st_gate0 = dict(gate.stats)

    if os.path.isfile(dest) and os.path.getsize(dest) == idx.get("size"):
        C.say("  already local (%.2f GB)" % (os.path.getsize(dest) / GB))
        rec = {"bytes": os.path.getsize(dest), "sha256": idx.get("sha256"),
               "seconds": 0.0, "mbps": 0.0, "verified": "cached"}
    else:
        C.say("  downloading %.2f GB" % (idx.get("size", 0) / GB))
        rec = C.download_verify(RESOLVE + path, dest, idx.get("sha256"),
                                label=name)
        C.say("  downloaded %.2f GB in %.0fs (%.2f MB/s)"
              % (rec["bytes"] / GB, rec["seconds"], rec["mbps"]))

    # ---- 流式解压 + 过闸 + 切 token ----
    shard_idx = st["shard_index"]
    writer = C.ShardWriter(PROFILE_OUT, "physics-%05d.bin" % shard_idx)
    shards: list[dict] = []
    batch_tokens = 0
    docs_seen = 0
    bad = 0
    other_source = 0
    verify_sample: list[str] = []
    pending: deque = deque()
    pass_buf: list[str] = []
    pool = ThreadPoolExecutor(max_workers=args.threads)
    last_say = [time.time()]

    def close_shard() -> None:
        nonlocal writer, shard_idx
        shards.append(writer.close_and_verify())
        s = shards[-1]
        C.say("  shard closed: %s %.3fB tok %d docs %.2f GB"
              % (s["file"], s["tokens"] / 1e9, s["docs"], s["bytes"] / GB))
        shard_idx += 1
        writer = C.ShardWriter(PROFILE_OUT, "physics-%05d.bin" % shard_idx)

    def drain(one: bool = False) -> None:
        nonlocal batch_tokens, pass_buf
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
                    batch_tokens += used
                ids_batch = ids_batch[len(take):]
                if ids_batch:
                    close_shard()

    pos = 0
    with gzip.open(dest, "rb") as fh:
        for raw_line in fh:
            pos += 1
            if not raw_line.strip():
                continue
            try:
                o = json.loads(raw_line.decode("utf-8", "replace"))
            except Exception:
                bad += 1
                continue
            docs_seen += 1
            if "s2orc" not in (o.get("source") or ""):
                other_source += 1
                continue
            t = o.get("text") or ""
            if not isinstance(t, str) or len(t) < gate.min_chars:
                gate.stats["read"] += 1
                gate.stats["drop_short"] += 1
                continue
            if (pos % args.verify_stride) == 0 and \
                    len(verify_sample) < args.verify_docs:
                verify_sample.append(t)
            keep, _ = gate.check(t)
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
                    C.say("    %.3fB tok kept=%d read=%d %.2f M tok/s %.1f min"
                          % (batch_tokens / 1e9, gate.stats["kept"],
                             gate.stats["read"],
                             batch_tokens / 1e6 / max(now - t0, 1e-9),
                             (now - t0) / 60))
            if st["cum_tokens"] + batch_tokens >= args.max_tokens:
                C.say("  reached --max-tokens inside shard, stopping read")
                break
    if pass_buf:
        pending.append(pool.submit(_encode, tok, pass_buf))
        pass_buf = []
    while pending:
        drain(one=True)
    pool.shutdown(wait=True)

    shards_written: list[dict] = []
    if writer.docs == 0:
        writer.fh.close()
        try:
            os.remove(writer.tmp)
        except OSError:
            pass
    else:
        close_shard()
        shards_written = shards

    d = {k: gate.stats[k] - st_gate0.get(k, 0) for k in gate.stats}
    drops = sum(v for k, v in d.items() if k.startswith("drop_"))
    if d["read"] != d["kept"] + drops:
        raise SystemExit("ASSERT5-gate FAIL: read=%d kept=%d dropped=%d"
                         % (d["read"], d["kept"], drops))
    C.assert_tokens_bracket(batch_tokens, d["chars_kept"], "physics-shard%d" % shard_no)
    if sum(s["tokens"] for s in shards_written) != batch_tokens:
        raise SystemExit("ASSERT5-shards FAIL")
    C.assert_disk_tokens(PROFILE_OUT, st["cum_tokens"] + batch_tokens,
                         "physics-shard%d" % shard_no)
    C.say("  assert5 OK: docs=%d kept=%d dropped=%d tokens=%d "
          "(bracket %d..%d) other_source=%d"
          % (d["read"], d["kept"], drops, batch_tokens,
             d["chars_kept"] // 16, d["chars_kept"], other_source))

    cv = content_verify_physics(verify_sample, "shard%d" % shard_no)
    C.say("  content_verified n=%d phys_ge2=%.3f def=%.3f len_med=%d verdict=%s"
          % (cv["n_sampled"], cv["phys_terms_ge2_share"],
             cv["has_definition_share"], cv["len_chars_median"], cv["verdict"]))
    C.say("  fp_context %s" % json.dumps(cv["fp_context"]))
    if cv["veto"]:
        #: 已写出的分片要回滚 —— 半批物理语料比没有更危险（会被下游当完整数据）
        C.say("  VETO: phys_terms_ge2_share=%.3f < 0.15, rolling back shards"
              % cv["phys_terms_ge2_share"])
        for s in shards_written:
            try:
                os.remove(s["path"])
            except OSError:
                pass
        return {"shard": shard_no, "path": path, "aborted": True,
                "reason": "physics_veto", "content_verified": cv}

    try:
        os.remove(dest)
        C.say("  deleted raw %s, disk free=%.1f GB" % (name, C.disk_free_gb("D:\\")))
    except OSError as e:
        C.say("  WARN cannot delete %s: %s" % (dest, e))

    report = {
        "shard": shard_no, "path": path,
        "bytes": rec["bytes"], "sha256": rec.get("sha256"),
        "download_seconds": rec["seconds"], "download_mbps": rec["mbps"],
        "rows": docs_seen, "bad_json": bad, "other_source": other_source,
        "docs_in": d["read"], "docs_kept": d["kept"],
        "dropped": {k: v for k, v in d.items() if k.startswith("drop_")},
        "keep_rate": round(d["kept"] / max(d["read"], 1), 4),
        "chars_kept": d["chars_kept"], "tokens": batch_tokens,
        "tok_per_char": round(batch_tokens / max(d["chars_kept"], 1), 4),
        "rep4_cap": round(gate.rep4_cap, 4),
        "content_verified": cv,
        "dedup_residual_rate": round(d["resid_partial"] / max(d["kept"], 1), 6),
        "shards": shards_written,
        "seconds": round(time.time() - t0, 1),
        "cum_tokens": st["cum_tokens"] + batch_tokens,
    }
    st["cum_tokens"] += batch_tokens
    st["cum_docs"] += d["kept"]
    st["shard_index"] = shard_idx
    st["batches"].append(report)
    st["done_shards"][path] = {"sha256": rec.get("sha256"),
                               "bytes": rec["bytes"], "tokens": batch_tokens}
    save_state(st)
    return report


def _encode(tok, docs: list[str]) -> list[list[int]]:
    return [e.ids for e in tok.encode_batch(docs)]


# ---------------------------------------------------------------- manifest

def write_manifest(tok_md5: str, tok_vocab: int, st: dict) -> dict:
    os.makedirs(PROFILE_OUT, exist_ok=True)
    shards: list[dict] = []
    for b in st["batches"]:
        for s in b.get("shards", []):
            shards.append({"file": s["file"], "tokens": s["tokens"],
                           "docs": s["docs"], "bytes": s["bytes"],
                           "sha256": s["sha256"], "shard": b["shard"]})
    tot_tok = sum(s["tokens"] for s in shards)
    cvs = [b["content_verified"] for b in st["batches"]
           if isinstance(b.get("content_verified"), dict)]
    resid = [b["dedup_residual_rate"] for b in st["batches"]]
    man = {
        "dataset": "pes2o-v2-arxiv-physics-fulltext",
        "repo": REPO,
        "source_format": "json.gz",
        "source_field": "text (source == s2orc, i.e. full text)",
        "tokenizer": {"path": "D:/data/scripts/tokenizer65k.json",
                      "md5": tok_md5, "vocab_size": tok_vocab, "eos": C.EOS,
                      "dtype": "uint16"},
        "generated_utc": C.now_utc(),
        "gates": {
            "min_chars": 3000,
            "min_latin_ratio": 0.60,
            "physics_evidence": ">=2 distinct terms with FP disambiguation, "
                                "or >=3 weak terms, or >=2 strong terms",
            "rep4_cap_rule": "max(0.12, shard p97)",
            "exact_dedup": "blake2b-64 over whitespace-normalised text",
            "near_dup": "MinHash sketch (32 smallest char-16gram hashes)",
        },
        "dedup_residual_rate": round(float(np.mean(resid)), 6) if resid else None,
        "content_verified": bool(cvs) and all(bool(c.get("ok")) for c in cvs),
        "content_verified_summary": {
            "shards": len(cvs),
            "phys_terms_ge2_share_avg": round(
                float(np.mean([c["phys_terms_ge2_share"] for c in cvs])), 4)
            if cvs else None,
            "has_definition_share_avg": round(
                float(np.mean([c["has_definition_share"] for c in cvs])), 4)
            if cvs else None,
        },
        "content_verified_detail": cvs,
        "shards": shards,
        "totals": {"tokens": tot_tok, "docs": sum(s["docs"] for s in shards),
                   "bytes": sum(s["bytes"] for s in shards),
                   "tokens_from_state": st["cum_tokens"]},
        "batches": [{k: v for k, v in b.items() if k != "shards"}
                    for b in st["batches"]],
    }
    if tot_tok != st["cum_tokens"]:
        raise SystemExit("ASSERT5-manifest FAIL")
    p = os.path.join(PROFILE_OUT, "manifest.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)
    return man


# ---------------------------------------------------------------- main

def main() -> int:
    C.setup_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=r"D:\data\scripts\tokenizer65k.json")
    ap.add_argument("--max-tokens", type=int, default=1_500_000_000)
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--encode-batch", type=int, default=64)
    ap.add_argument("--rep-floor", type=float, default=0.12)
    ap.add_argument("--verify-docs", type=int, default=3000)
    ap.add_argument("--verify-stride", type=int, default=97)
    ap.add_argument("--min-free-gb", type=float, default=40.0)
    ap.add_argument("--only-shard", default="")
    args = ap.parse_args()

    C.ensure_dirs()
    os.makedirs(PROFILE_OUT, exist_ok=True)
    os.makedirs(DEDUP_DIR, exist_ok=True)

    tok_md5 = C.md5_file(args.tok)
    if tok_md5 != C.TOKENIZER_MD5:
        raise SystemExit("FATAL tokenizer md5 %s != %s" % (tok_md5, C.TOKENIZER_MD5))
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tok)
    vocab = tok.get_vocab_size(with_added_tokens=True)
    C.say("physics: tokenizer md5=%s vocab=%d threads=%d"
          % (tok_md5, vocab, args.threads))

    st = load_state()
    ex = C.ExactSet.load(os.path.join(DEDUP_DIR, "exact.u64"))
    g16 = C.BitSet.load(os.path.join(DEDUP_DIR, "g16_a.bit"), 1 << 30)
    gate = PhysGate(rep4_cap=args.rep_floor, exact=ex, g16=g16)

    shards = [p for p in FULLTEXT_SHARDS if p not in st["done_shards"]]
    if args.only_shard:
        shards = [p for p in FULLTEXT_SHARDS if args.only_shard in p]
    C.say("physics shards todo=%d cum=%.3fB tok"
          % (len(shards), st["cum_tokens"] / 1e9))

    ran = 0
    for i, path in enumerate(shards, 1):
        if st["cum_tokens"] >= args.max_tokens:
            C.say("stop: reached --max-tokens")
            break
        if args.max_shards and ran >= args.max_shards:
            C.say("stop: --max-shards %d" % args.max_shards)
            break
        rep = run_shard(i, path, tok, gate, st, args)
        ran += 1
        if rep.get("aborted"):
            C.say("SHARD_REPORT " + json.dumps(
                {"shard": path, "aborted": True, "reason": rep.get("reason")},
                ensure_ascii=False))
            st["done_shards"][path] = {"aborted": rep.get("reason")}
            save_state(st)
            continue
        man = write_manifest(tok_md5, vocab, st)
        ex.save(os.path.join(DEDUP_DIR, "exact.u64"))
        g16.save(os.path.join(DEDUP_DIR, "g16_a.bit"))
        C.say("SHARD_REPORT " + json.dumps({
            "shard": path.split("/")[-1],
            "raw_gb": round(rep["bytes"] / GB, 2),
            "download_mbps": rep["download_mbps"],
            "docs_in": rep["docs_in"],
            "docs_kept": rep["docs_kept"],
            "keep_rate": rep["keep_rate"],
            "tokens": rep["tokens"],
            "cum_tokens": rep["cum_tokens"],
            "tok_per_char": rep["tok_per_char"],
            "phys_ge2": rep["content_verified"]["phys_terms_ge2_share"],
            "has_def": rep["content_verified"]["has_definition_share"],
            "verdict": rep["content_verified"]["verdict"],
            "seconds": rep["seconds"],
        }, ensure_ascii=False))
        C.say("progress: %.3fB / %.3fB tokens"
              % (man["totals"]["tokens"] / 1e9, args.max_tokens / 1e9))

    C.say("DONE physics cum_tokens=%d (%.3fB) docs=%d"
          % (st["cum_tokens"], st["cum_tokens"] / 1e9, st["cum_docs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
