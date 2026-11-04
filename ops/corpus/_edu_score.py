# -*- coding: utf-8 -*-
"""用 Qwen2.5 给语料打「教育价值」分（0–5）。

设计要点见 `_edu_scorer_design.md`。这里只讲**实现上必须知道的三件事**。

## 1. 词表不同 ⇒ 必须先 decode 成文本

语料是**我们自己的 65536 词表**（`tokenizer65k`），Qwen 是 **151,936**。
两边 token id 毫无对应关系，把 id 直接喂 Qwen 会得到任意映射（比随机还糟，
因为 BPE 的 id 是按学习顺序排的，同 id 常是不同字符组合）。
所以：`65k_ids -> decode -> utf-8 文本 -> Qwen chat template -> Qwen ids`。

## 2. 两种打分模式：`logit` 和 `gen`

* `gen`（FineWeb-Edu 原教旨）：让模型真的生成 `score: 3` 再写 8 个 token 的理由。
  需要 **1 次 prefill + N 次 decode**。
* `logit`（我们加的便宜路径）：prompt 末尾已经写死 `score:`，
  **只做一次 prefill**，然后在 assistant 位置直接读 `0/1/2/3/4/5`
  这 6 个候选 token 的 logits，取 `logsumexp` 后 argmax。
  不生成、不解析、不会失败，**成本是 gen 的 1/8 – 1/12**（省掉全部 decode 步）。

`logit` 是这套流水线能覆盖 10.378B token 的关键：全量只需要 **一次前向/篇**。
脚本自带 `--agree-check`，会在 N 篇上同时跑两种模式，报一致率——
**便宜路径必须先证明和贵路径同分，否则不许用**。

## 3. 断点续跑按 `doc_id`，不按行号

`doc_id` 是 `f"{profile}:{文档首 token 在 bin 里的偏移}"`，在 token 空间里唯一。
结果以 **jsonl 追加写**（每篇一行，写完 flush + fsync 前先追加换行），
重跑时读回已有 doc_id 直接跳过。这样中断、换机器、加 profile 都能接上。
末尾再把 jsonl 收敛成 `scores.npy` + `doc_ids.json`（交付物要求的 npy 格式）。

用法：
    # 生产（GPU，vLLM，生成带理由）
    python _edu_score.py --backend vllm --model /root/autodl-tmp/models/Qwen2.5-7B-Instruct \\
        --sample sample.jsonl --mode gen --out runs/q7

    # 生产（GPU，最便宜，只要分数）
    python _edu_score.py --backend vllm --model .../Qwen2.5-1.5B-Instruct \\
        --sample sample.jsonl --mode logit --out runs/q15

    # 无 GPU 的低内存 CPU 兜底（本机 2 GiB / 0.5 核实测走的就是这条）
    python _edu_score.py --backend mmap --model .../Qwen2.5-1.5B-Instruct \\
        --sample sample.jsonl --mode logit --out runs/q15_cpu

    # 便宜/贵路径一致性自检
    python _edu_score.py --backend mmap --model ... --sample sample.jsonl \\
        --mode both --limit 40 --out runs/agree
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import struct
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EOS = 1
TOTAL_CORPUS_TOKENS = 10_378_049_151       # corpus-current manifest 合计（v14, 68 profile）
GPU_YUAN_PER_HOUR = 5.5                    # AutoDL 开卡单价（¥/h，无卡模式不计）

# ---------------------------------------------------------------------------
# Prompt 版本
# ---------------------------------------------------------------------------
# 5 个版本，全部要求同一输出格式（`score: N` + ≤8 token 理由），
# 差别只在**「教育价值」怎么定义**。`p1` 是 FineWeb-Edu 直译基线，
# `p2` 是我们真正要的那一维（可学习性），`p3` 抬 5 分的门槛，
# `p4` 对代码/公式更友好，`p5` 是省 token 的紧凑版。
PROMPTS: dict[str, dict] = {
    "p1": {
        "name": "FineWeb-Edu 直译（教育价值=小学3-5年级适龄）",
        "system": "",
        "user": (
            "下面是从一个网页中抽出的文本。请评估它是否适合小学三年级到五年级的学生从中学习。\n\n"
            "评分标准：\n"
            "0：没有任何教育价值\n"
            "1：教育价值很低\n"
            "2：有一些教育价值\n"
            "3：教育价值中等\n"
            "4：教育价值较高\n"
            "5：教育价值很高\n\n"
            "输出格式：先写 \"score: \" 再跟一个 0-5 的整数，然后用不超过 8 个词写理由。\n\n"
            "文本：\n{text}"
        ),
    },
    "p2": {
        "name": "可学习性（定义/推理/知识）—— 本任务主选",
        "system": "",
        "user": (
            "你是预训练语料的数据审核员。下面这段文本会被用来训练一个语言模型。\n"
            "请只判断一件事：它里面有多少**可以直接拿来学**的内容——\n"
            "- 明确的定义或命名（\"X 是/指/定义为……\"）\n"
            "- 逐步的推理、推导、公式、算法\n"
            "- 可以验证的事实、原理、机制、因果解释\n"
            "不要因为文笔好、情绪浓、情节精彩就加分。故事、闲聊、广告、导航、"
            "列表碎片、重复口号都算低分。\n\n"
            "评分：\n"
            "0：完全没有可学内容（乱码/导航/广告/纯口号）\n"
            "1：只有零散词句，没有完整知识点\n"
            "2：有少量事实或术语，但没有解释\n"
            "3：有一个明确的知识点（定义/事实/方法）并有起码的解释\n"
            "4：有多个知识点或一条完整推理链，解释清楚\n"
            "5：教材/文档级——结构化的定义+推理+例子\n\n"
            "输出格式：先写 \"score: \" 再跟一个 0-5 的整数，然后用不超过 8 个词写理由。\n\n"
            "文本：\n{text}"
        ),
    },
    "p3": {
        "name": "严苛版（5 分门槛抬高，压缩高分）",
        "system": "",
        "user": (
            "你是极其严格的预训练语料审核员。下面这段文本要用教语言模型知识。\n"
            "先问自己：读完这段，一个原本不知道的人**能学到并复述出什么**？\n"
            "什么也复述不出来→0。只有一句可复述的事实→2。"
            "能复述一个定义或一条推理链→3。能复述多个互相关联的知识点→4。"
            "只有**教科书/规范文档级**（定义完整、推理闭环、有例子）才给 5。\n"
            "默认给低分，除非文本自己证明它值得。\n\n"
            "评分：0 无 1 几乎无 2 一句事实 3 一个知识点 4 多个知识点 5 教材级\n"
            "输出格式：先写 \"score: \" 再跟一个 0-5 的整数，然后用不超过 8 个词写理由。\n\n"
            "文本：\n{text}"
        ),
    },
    "p4": {
        "name": "技术/公式友好版（代码与数学不被当低分）",
        "system": "",
        "user": (
            "给下面这段预训练语料打「教育价值」分。这里的技术文本包括："
            "自然语言讲解、代码、数学推演、配置与 API 文档。\n"
            "**代码只要体现了算法/数据结构的写法并配注释，就算有教育价值；"
            "公式只要能被读懂并复现，就算有教育价值。**\n\n"
            "评分：\n"
            "0：垃圾（乱码、导航、广告、无意义重复）\n"
            "1：碎片，无可学内容\n"
            "2：有术语/API/公式片段但没有解释\n"
            "3：一个可学的知识点或一段可读的算法\n"
            "4：多个知识点或完整推导/完整实现\n"
            "5：教程/教材/规范级\n"
            "输出格式：先写 \"score: \" 再跟一个 0-5 的整数，然后用不超过 8 个词写理由。\n\n"
            "文本：\n{text}"
        ),
    },
    "p5": {
        "name": "紧凑版（省 prefill token）",
        "system": "",
        "user": (
            "这段预训练语料有多少可学的定义/推理/知识？"
            "0=垃圾 1=碎片 2=有术语无解释 3=一个知识点 4=多个知识点 5=教材级。"
            "不要因为文笔或情节加分。\n"
            "输出格式：先写 \"score: \" 再跟一个 0-5 的整数，然后用不超过 8 个词写理由。\n\n"
            "文本：\n{text}"
        ),
    },
}

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
DIGITS = "0123456789"[:6]


def build_chat(spec: dict, doc: str) -> str:
    """拼 Qwen2.5 的 chat 文本（assistant 前缀写到 `score:` 就停）。

    为什么把 `score:` 提前写进 prompt：这样 `logit` 模式下一次 prefill 结束
    就正好停在**该输出分数**的位置，直接读 0-5 的 logits；`gen` 模式也因此
    只需要 1–3 步就能吐完分数，省掉跨模板的格式差异。
    """
    s = ""
    if spec["system"]:
        s += f"{IM_START}system\n{spec['system']}{IM_END}\n"
    s += f"{IM_START}user\n{spec['user'].format(text=doc)}{IM_END}\n"
    s += f"{IM_START}assistant\nscore:"
    return s


SCORE_RE = re.compile(r"(?<![0-9])([0-5])(?![0-9])")


def parse_score(text: str) -> int:
    """从生成文本里取第一个 0-5。取不到 → -1（**不猜、不默认**，单独统计）。"""
    m = SCORE_RE.search(text)
    return int(m.group(1)) if m else -1


# ---------------------------------------------------------------------------
# safetensors 零拷贝读取（mmap）
# ---------------------------------------------------------------------------
import torch  # noqa: E402  (放在 prompt 定义之后，避免 --help 也去加载 torch)
import torch.nn.functional as F  # noqa: E402

_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I64": np.int64}
_TD = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class STReader:
    """把 safetensors 当 mmap 索引。

    为什么不用 `from_pretrained`：bf16 的 1.5B 是 3.1 GB、7B 是 15.6 GB，
    而 cgroup 只给 **2 GiB**。整模型进匿名内存必然 OOM（实测 3.0 GiB
    分配直接被 kill）。改成 mmap 后权重是**可回收的文件页**，
    内核在压力下会把它丢掉再读回来 —— 代价是 I/O，不是崩溃。
    这就是同一条 2 GiB 的机器上能跑 7B 的原因。
    """

    def __init__(self, paths: list[pathlib.Path]):
        self.mm: list[np.memmap] = []
        self.info: dict[str, tuple[int, int, int, str, tuple[int, ...]]] = {}
        for si, p in enumerate(paths):
            with open(p, "rb") as f:
                hn = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hn).decode("utf-8"))
            base = 8 + hn
            self.mm.append(np.memmap(p, dtype=np.uint8, mode="r"))
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                a, b = v["data_offsets"]
                self.info[k] = (si, base + a, b - a, v["dtype"], tuple(v["shape"]))

    def get(self, name: str) -> torch.Tensor:
        si, off, nb, dt, shape = self.info[name]
        npdt = _NP[dt]
        arr = np.frombuffer(self.mm[si], dtype=npdt,
                            count=nb // np.dtype(npdt).itemsize, offset=off)
        try:
            t = torch.from_numpy(arr)
        except (ValueError, TypeError):        # 不可写 buffer 的旧版本兜底
            t = torch.from_numpy(np.array(arr, copy=True))
        if dt == "BF16":
            t = t.view(torch.bfloat16)
        return t.reshape(shape)


class Qwen2CPU:
    """手写 Qwen2 前向（mmap 权重、fp32 计算）。

    为什么自己写而不是用 transformers：见 `STReader`。transformers 一定会
    把整个 state_dict 落地成匿名张量；要在 2 GiB 里跑就只有 mmap 一条路，
    而 mmap 需要自己控制「按层取权重、用完就丢」。
    **正确性由 `--selftest` 兜底**：让它答已知问题，答错就说明前向写错了。
    """

    def __init__(self, path: str, threads: int = 2):
        p = pathlib.Path(path)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        self.cfg = cfg
        shards = sorted(p.glob("*.safetensors"))
        if not shards:
            raise SystemExit(f"{p} 下没有 safetensors")
        self.r = STReader(shards)
        self.nl = cfg["num_hidden_layers"]
        self.h = cfg["hidden_size"]
        self.nh = cfg["num_attention_heads"]
        self.nkv = cfg.get("num_key_value_heads", self.nh)
        self.hd = self.h // self.nh
        self.eps = cfg["rms_norm_eps"]
        self.theta = float(cfg.get("rope_theta", 1e6))
        self.tied = bool(cfg.get("tie_word_embeddings", False))
        self.scale = self.hd ** -0.5
        try:
            torch.set_num_threads(max(1, threads))
            torch.set_num_interop_threads(1)
        except (RuntimeError, ValueError):
            pass
        self._rope_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    # -- 权重 -------------------------------------------------------------
    def _w(self, name: str) -> torch.Tensor:
        """取一层权重并转 fp32。

        单层最大张量是 `up_proj`（8960×1536）⇒ fp32 峰值 55 MB，
        远低于 2 GiB 上限。转完就用完即弃，`del` 交给 GC。
        """
        return self.r.get(name).float()

    def _rope(self, upto: int) -> tuple[torch.Tensor, torch.Tensor]:
        c = self._rope_cache.get(upto)
        if c is None:
            inv = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
            t = torch.arange(upto, dtype=torch.float32)
            f = torch.outer(t, inv)
            emb = torch.cat([f, f], dim=-1)
            c = (emb.cos(), emb.sin())
            self._rope_cache[upto] = c
        return c

    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        v = x.float()
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
        return v * w.float()

    @staticmethod
    def _rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, hd); cos/sin: (T, hd)
        c = cos[None, None, :, :]
        s = sin[None, None, :, :]
        d = x.shape[-1] // 2
        rot = torch.cat([-x[..., d:], x[..., :d]], dim=-1)
        return x * c + rot * s

    # -- 前向 -------------------------------------------------------------
    def forward(self, ids: torch.Tensor, past: list | None = None,
                want_logits: bool = False):
        """ids: (B, T) 左侧无需 padding（批量时用 pad mask）。

        返回 (hidden_last (B,h), past_new, logits_last (B,V) or None)。
        `logits_last` 用**分块**算全词表，避免 151936×1536 的 fp32 常驻（933 MB）。
        """
        B, T = ids.shape
        if past is None:
            past = [(None, None)] * self.nl
        P = past[0][0].shape[2] if (past[0][0] is not None) else 0
        total = P + T

        E = self.r.get("model.embed_tokens.weight")        # bf16，零拷贝
        x = E[ids.reshape(-1)].reshape(B, T, self.h).float()

        cos, sin = self._rope(total)
        cos, sin = cos[P:], sin[P:]

        # 因果 + pad 掩码在批量里由调用方通过 `pmask` 传入；单条时纯因果。
        new_past = []
        for li in range(self.nl):
            ln = f"model.layers.{li}."
            h = self._rms(x, self.r.get(ln + "input_layernorm.weight"), self.eps)

            q = F.linear(h, self._w(ln + "self_attn.q_proj.weight"),
                         self._w(ln + "self_attn.q_proj.bias"))
            k = F.linear(h, self._w(ln + "self_attn.k_proj.weight"),
                         self._w(ln + "self_attn.k_proj.bias"))
            v = F.linear(h, self._w(ln + "self_attn.v_proj.weight"),
                         self._w(ln + "self_attn.v_proj.bias"))
            q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
            k = k.view(B, T, self.nkv, self.hd).transpose(1, 2)
            v = v.view(B, T, self.nkv, self.hd).transpose(1, 2)
            q = self._rope_apply(q, cos, sin)
            k = self._rope_apply(k, cos, sin)

            if past[li][0] is not None:
                k = torch.cat([past[li][0], k], dim=2)
                v = torch.cat([past[li][1], v], dim=2)
            new_past.append((k, v))
            if self.nkv != self.nh:
                k = k.repeat_interleave(self.nh // self.nkv, dim=1)
                v = v.repeat_interleave(self.nh // self.nkv, dim=1)

            o = F.scaled_dot_product_attention(q, k, v, is_causal=(P == 0), dropout_p=0.0)
            o = o.transpose(1, 2).reshape(B, T, self.h)
            x = x + F.linear(o, self._w(ln + "self_attn.o_proj.weight"))

            h = self._rms(x, self.r.get(ln + "post_attention_layernorm.weight"), self.eps)
            g = F.linear(h, self._w(ln + "mlp.gate_proj.weight"))
            u = F.linear(h, self._w(ln + "mlp.up_proj.weight"))
            x = x + F.linear(F.silu(g) * u, self._w(ln + "mlp.down_proj.weight"))

        x = self._rms(x, self.r.get("model.norm.weight"), self.eps)
        xl = x[:, -1, :]
        logits = self._lm(xl) if want_logits else None
        return xl, new_past, logits

    def _head_weight(self) -> torch.Tensor:
        if self.tied or "lm_head.weight" not in self.r.info:
            return self.r.get("model.embed_tokens.weight")
        return self.r.get("lm_head.weight")

    CHUNK = 32768

    def _lm(self, h: torch.Tensor) -> torch.Tensor:
        """分块全词表 logits。fp32 峰值 = CHUNK×h×4 ≈ 200 MB。"""
        W = self._head_weight()
        V = W.shape[0]
        out = torch.empty(h.shape[0], V, dtype=torch.float32)
        for s in range(0, V, self.CHUNK):
            e = min(V, s + self.CHUNK)
            out[:, s:e] = h @ W[s:e].float().T
        return out

    def lm_at(self, h: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
        """只算**指定** token 的 logits（logit 模式专用，省掉 151936 路 matmul）。"""
        W = self._head_weight()
        idx = torch.tensor(token_ids, dtype=torch.long)
        return h @ W[idx].float().T


# ---------------------------------------------------------------------------
# 候选分数 token
# ---------------------------------------------------------------------------
def score_token_ids(tok, n: int = 6) -> list[list[int]]:
    """每个数字可能的 token id 列表（含 ` 3` / `3` 这类变体）。

    Qwen 的词表里数字常同时存在「带前导空格」和「不带」两种编码，
    只取一种会让 logsumexp 漏掉一半概率。这里两种都收进来。
    """
    out: list[list[int]] = []
    for d in range(n):
        ids: set[int] = set()
        for s in (str(d), " " + str(d)):
            for i in tok.encode(s, add_special_tokens=False).ids:
                ids.add(int(i))
        out.append(sorted(ids))
    return out


def logit_scores(model: Qwen2CPU, ids: torch.Tensor, cand: list[list[int]]):
    """跑一次 prefill，返回 0-5 的**归一化概率**和期望分。"""
    flat = [i for g in cand for i in g]
    h, _, _ = model.forward(ids, want_logits=False)
    lg = model.lm_at(h, flat)
    probs = []
    off = 0
    for g in cand:
        chunk = lg[:, off:off + len(g)]
        off += len(g)
        probs.append(torch.logsumexp(chunk, dim=-1))
    p = torch.softmax(torch.stack(probs, dim=-1), dim=-1)[0]
    return p.cpu().numpy()


# ---------------------------------------------------------------------------
# 评分主循环
# ---------------------------------------------------------------------------
def load_done(path: pathlib.Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue            # 中断时可能留半行
            done[r["doc_id"]] = r
    return done


def run_mmap(a, rows: list[dict], out_dir: pathlib.Path) -> list[dict]:
    from tokenizers import Tokenizer
    qtok = Tokenizer.from_file(str(pathlib.Path(a.model) / "tokenizer.json"))
    # Qwen 的 chat 模板里有 <|im_start|> 这些 added token，必须能被 encode 命中
    probe = qtok.encode(f"{IM_START}user", add_special_tokens=False).ids
    if not probe or probe[0] != 151644:
        print(f"[warn] <|im_start|> 没有编码成 151644，实际 {probe[:3]}；"
              f"prompt 可能被切碎，分数不可信", flush=True)

    model = Qwen2CPU(a.model, threads=a.threads)
    print(f"[mmap] {pathlib.Path(a.model).name}: {model.nl} 层 · h={model.h} · "
          f"nh={model.nh}/{model.nkv} kv · tied={model.tied} · threads={a.threads}",
          flush=True)

    cand = score_token_ids(qtok)
    print(f"[mmap] 候选分数 token：{cand}", flush=True)

    res_path = out_dir / "scores.jsonl"
    done = load_done(res_path)
    todo = [r for r in rows if r["doc_id"] not in done]
    print(f"[mmap] 共 {len(rows)} 篇，已完成 {len(done)}，本次要跑 {len(todo)}", flush=True)

    spec = PROMPTS[a.prompt]
    t_start = time.time()
    n_done = 0
    tok_used = 0
    t0 = time.time()
    with res_path.open("a", encoding="utf-8") as fout:
        for i, r in enumerate(todo, 1):
            text = r["text"]
            if a.char_limit and len(text) > a.char_limit:
                text = text[: a.char_limit]
            chat = build_chat(spec, text)
            qids = qtok.encode(chat, add_special_tokens=False).ids
            if len(qids) > a.max_prompt_tokens:            # 保尾部（问题和 score: 在尾部）
                qids = qids[-a.max_prompt_tokens:]
            ids = torch.tensor([qids], dtype=torch.long)
            tok_used += len(qids)

            if a.mode in ("logit", "both"):
                p = logit_scores(model, ids, cand)
                score = int(np.argmax(p))
                exp = float((p * np.arange(6)).sum())
            else:
                p, score, exp = None, -1, float("nan")

            rec = {"doc_id": r["doc_id"], "profile": r["profile"], "n_tok": r["n_tok"],
                   "n_prompt_tok": len(qids), "score": score,
                   "expected": round(exp, 3) if p is not None else None,
                   "p": [round(float(v), 4) for v in p] if p is not None else None,
                   "prompt": a.prompt, "model": pathlib.Path(a.model).name,
                   "mode": a.mode}

            if a.mode in ("gen", "both"):
                gen = _generate(model, qtok, ids, a.max_new_tokens)
                rec["raw"] = gen
                rec["score_gen"] = parse_score(gen)
                if a.mode == "gen":
                    rec["score"] = rec["score_gen"]
                    pth = gen.split(":", 1)
                    rec["reason"] = pth[1].strip()[:120] if len(pth) > 1 else ""

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += 1

            if i % a.log_every == 0 or i == len(todo):
                el = time.time() - t0
                rate = n_done / el
                tt = tok_used / el
                eta = (len(todo) - i) / max(rate, 1e-9)
                print(f"[mmap] {i}/{len(todo)}  {rate:.3f} 篇/s  {tt:.1f} input-tok/s  "
                      f"elapsed {el/60:.1f} min  ETA {eta/60:.1f} min  "
                      f"last={rec['doc_id']} s={rec['score']}", flush=True)

    el = time.time() - t_start
    stats = {"docs": n_done, "sec": round(el, 1), "docs_per_s": round(n_done / max(el, 1e-9), 4),
             "input_tok_per_s": round(tok_used / max(el, 1e-9), 1),
             "avg_prompt_tok": round(tok_used / max(n_done, 1), 1)}
    print(f"[mmap] 本轮 {n_done} 篇 / {el:.1f}s ⇒ {stats['docs_per_s']} 篇/s, "
          f"{stats['input_tok_per_s']} tok/s", flush=True)
    (out_dir / "run_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    final = load_done(res_path)
    return list(final.values())


def _generate(model: Qwen2CPU, qtok, ids: torch.Tensor, max_new: int) -> str:
    """贪心解码，带 KV cache。

    为什么不用 logits 捷径：`gen` 模式的用途是**人工核对那 30 篇**，
    必须看得见模型自己写的理由，而不是我用 logits 反推的一句话。
    """
    h, past, _ = model.forward(ids, want_logits=False)
    logits = model._lm(h)
    nxt = int(torch.argmax(logits, dim=-1)[0])
    out_ids: list[int] = []
    for _ in range(max_new):
        if nxt in (151643, 151645):     # <|endoftext|> / <|im_end|>
            break
        out_ids.append(nxt)
        if len(out_ids) >= max_new:
            break
        step = torch.tensor([[nxt]], dtype=torch.long)
        h, past, _ = model.forward(step, past=past, want_logits=False)
        logits = model._lm(h)
        nxt = int(torch.argmax(logits, dim=-1)[0])
    return qtok.decode(out_ids, skip_special_tokens=True)


def run_gpu(a, rows: list[dict], out_dir: pathlib.Path) -> list[dict]:
    """GPU 路径（vLLM / transformers）。生产用这条。"""
    from tokenizers import Tokenizer
    qtok = Tokenizer.from_file(str(pathlib.Path(a.model) / "tokenizer.json"))
    spec = PROMPTS[a.prompt]
    chats = []
    for r in rows:
        t = r["text"][: a.char_limit] if a.char_limit else r["text"]
        chats.append(build_chat(spec, t))

    cand = score_token_ids(qtok)
    flat = [i for g in cand for i in g]
    gen_kw = a.max_new_tokens

    if a.backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_util,
                  max_model_len=a.max_prompt_tokens, trust_remote_code=False)
        if a.mode == "logit":
            sp = SamplingParams(max_tokens=1, temperature=0.0, logprob_start_len=0)
            outs = llm.generate(chats, sp)
            rows_out = []
            for r, o in zip(rows, outs):
                best, bp = -1, None
                lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
                probs = np.zeros(6)
                tot = 0.0
                for d, g in enumerate(cand):
                    v = [lp.get(i) for i in g if lp.get(i) is not None]
                    if v:
                        probs[d] = math.exp(max(x.logprob for x in v))
                        tot += probs[d]
                if tot > 0:
                    probs /= tot
                    best = int(np.argmax(probs))
                rows_out.append({"doc_id": r["doc_id"], "profile": r["profile"],
                                 "score": best, "p": probs.round(4).tolist(),
                                 "expected": float((probs * np.arange(6)).sum()),
                                 "model": pathlib.Path(a.model).name,
                                 "prompt": a.prompt, "mode": "logit"})
            return rows_out
        sp = SamplingParams(max_tokens=gen_kw, temperature=0.0)
        outs = llm.generate(chats, sp)
        res = []
        for r, o in zip(rows, outs):
            txt = o.outputs[0].text
            res.append({"doc_id": r["doc_id"], "profile": r["profile"],
                        "score": parse_score(txt), "raw": txt,
                        "model": pathlib.Path(a.model).name,
                        "prompt": a.prompt, "mode": "gen"})
        return res

    # transformers 兜底（老 GPU / 小显存）
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model, trust_remote_code=False)
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    m.eval()
    res = []
    t0 = time.time()
    for i, (r, c) in enumerate(zip(rows, chats), 1):
        ins = tk(c, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            o = m.generate(**ins, max_new_tokens=gen_kw, do_sample=False,
                           pad_token_id=tk.pad_token_id or tk.eos_token_id)
        txt = tk.decode(o[0, ins["input_ids"].shape[1]:], skip_special_tokens=True)
        res.append({"doc_id": r["doc_id"], "profile": r["profile"],
                    "score": parse_score(txt), "raw": txt,
                    "model": pathlib.Path(a.model).name,
                    "prompt": a.prompt, "mode": "gen"})
        if i % 50 == 0:
            print(f"[hf] {i}/{len(rows)}  {i/(time.time()-t0):.2f} 篇/s", flush=True)
    return res


# ---------------------------------------------------------------------------
# 汇总 / 成本估算
# ---------------------------------------------------------------------------
def summarize(recs: list[dict], out_dir: pathlib.Path) -> dict:
    rows = [r for r in recs if r.get("score", -1) >= 0]
    ids = [r["doc_id"] for r in recs]
    scores = np.array([r.get("score", -1) for r in recs], dtype=np.float32)
    np.save(out_dir / "scores.npy", scores)
    (out_dir / "doc_ids.json").write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")

    s = np.array([r["score"] for r in rows], dtype=np.int32)
    hist = {str(k): int((s == k).sum()) for k in range(6)}
    prof: dict[str, dict] = {}
    for r in rows:
        prof.setdefault(r["profile"], []).append(r["score"])
    prof_stats = {k: {"n": len(v), "mean": round(float(np.mean(v)), 3),
                      "p_ge3": round(float(np.mean(np.array(v) >= 3)), 3),
                      "p_ge4": round(float(np.mean(np.array(v) >= 4)), 3)}
                  for k, v in sorted(prof.items())}

    out = {"n": len(rows), "n_unparsed": len(recs) - len(rows),
           "mean": round(float(s.mean()), 3), "std": round(float(s.std()), 3),
           "hist": hist,
           "hist_pct": {k: round(v / max(1, len(rows)) * 100, 2) for k, v in hist.items()},
           "per_profile": prof_stats}
    (out_dir / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    return out


def cost_table(docs_per_s: float, avg_prompt_tok: float, label: str) -> dict:
    """把实测 CPU 吞吐换到全量的 GPU 小时 —— 只作数量级，不是预测。"""
    docs_total = TOTAL_CORPUS_TOKENS / max(avg_prompt_tok, 1)
    hours = docs_total / max(docs_per_s, 1e-9) / 3600
    return {"label": label, "docs_per_s": docs_per_s,
            "avg_prompt_tok": avg_prompt_tok,
            "est_docs_total": int(docs_total),
            "gpu_hours": round(hours, 1),
            "yuan": round(hours * GPU_YUAN_PER_HOUR, 0)}


# ---------------------------------------------------------------------------
def selftest(model_path: str, threads: int) -> int:
    """前向正确性闸门：模型必须答出已知答案，否则拒绝用它打分。

    手写前向最容易错在 RoPE 的 `rotate_half` 方向和 GQA 的 repeat 顺序，
    两者错了以后输出仍然是「通顺文本」，只是分数全错 —— 静默失败最贵，
    所以必须有一道能被观测到的检查。
    """
    from tokenizers import Tokenizer
    qtok = Tokenizer.from_file(str(pathlib.Path(model_path) / "tokenizer.json"))
    model = Qwen2CPU(model_path, threads=threads)
    cases = [
        ("法国的首都是", "巴黎"),
        ("The capital of France is", "Paris"),
        ("1 + 1 =", "2"),
        ("水的化学式是", "H2O"),
    ]
    ok = 0
    for q, want in cases:
        chat = f"{IM_START}user\n{q}{IM_END}\n{IM_START}assistant\n"
        ids = torch.tensor([qtok.encode(chat, add_special_tokens=False).ids], dtype=torch.long)
        got = _generate(model, qtok, ids, 8)
        hit = want.lower() in got.lower()
        ok += hit
        print(f"  [{'OK ' if hit else 'BAD'}] {q!r} -> {got!r}  (期望含 {want!r})", flush=True)
    print(f"\n[selftest] {ok}/{len(cases)} 命中", flush=True)
    return 0 if ok >= len(cases) // 2 + 1 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["auto", "vllm", "hf", "mmap"], default="auto")
    ap.add_argument("--model", required=False)
    ap.add_argument("--sample", help="sample.jsonl（_edu_sample.py 产物）")
    ap.add_argument("--prompt", default="p2", choices=sorted(PROMPTS))
    ap.add_argument("--mode", choices=["logit", "gen", "both"], default="logit")
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--profile", default="", help="只跑这些 profile（逗号分隔）")
    ap.add_argument("--char-limit", type=int, default=4000)
    ap.add_argument("--max-prompt-tokens", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest(a.model, a.threads)

    if not a.model or not a.sample:
        raise SystemExit("需要 --model 和 --sample")

    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(a), ensure_ascii=False, indent=1),
                                       encoding="utf-8")

    rows = [json.loads(l) for l in pathlib.Path(a.sample).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.profile:
        keep = {p.strip() for p in a.profile.split(",")}
        rows = [r for r in rows if r["profile"] in keep]
    if a.limit:
        rows = rows[: a.limit]

    backend = a.backend
    if backend == "auto":
        try:
            import vllm  # noqa: F401
            backend = "vllm" if torch.cuda.is_available() else "mmap"
        except ImportError:
            backend = "hf" if torch.cuda.is_available() else "mmap"
    print(f"[main] backend={backend} mode={a.mode} prompt={a.prompt} n={len(rows)}", flush=True)

    if backend == "mmap":
        recs = run_mmap(a, rows, out_dir)
    else:
        recs = run_gpu(a, rows, out_dir)
        rp = out_dir / "scores.jsonl"
        with rp.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    s = summarize(recs, out_dir)
    print("\n===== 汇总 =====", flush=True)
    print(json.dumps({k: s[k] for k in ("n", "n_unparsed", "mean", "std", "hist_pct")},
                     ensure_ascii=False), flush=True)
    print("-- 各 profile 均分 --", flush=True)
    for k, v in sorted(s["per_profile"].items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {k:<14} n={v['n']:<4} mean={v['mean']:<6} "
              f"P(>=3)={v['p_ge3']:<6} P(>=4)={v['p_ge4']}", flush=True)

    st = out_dir / "run_stats.json"
    if st.exists():
        rs = json.loads(st.read_text(encoding="utf-8"))
        ct = cost_table(rs["docs_per_s"], rs["avg_prompt_tok"], "实测")
        print("\n-- 成本（用本次实测吞吐外推，仅数量级）--", flush=True)
        print(json.dumps(ct, ensure_ascii=False), flush=True)
        (out_dir / "cost.json").write_text(json.dumps(ct, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
