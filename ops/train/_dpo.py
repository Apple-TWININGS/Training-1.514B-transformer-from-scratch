#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DPO（Direct Preference Optimization）偏好优化训练器 —— V33 英语翻译臂 SFT 之后用。

与 `_grpo.py` 同一套约定：从 checkpoint 的 meta.arch_cfg 建 GPT500（复用 SFT 的
`build_from_ckpt`，含 compile/DDP 前缀剥离、tie 推断、顶层 arch 合并），存盘也带
meta.arch_cfg，所以 `ops/eval/_eval610.py` 的 `build()` 可以直接重建模型。

算法（Rafailov et al. 2023）
----------------------------
    sumlogp(y|x) = 答案 token（含 EOS）的 logprob 之和；prompt 段用 -100 遮掉；
    margin = beta * ((sumlogp_pi(chosen) - sumlogp_pi(rejected))
                     - (sumlogp_ref(chosen) - sumlogp_ref(rejected)))
    loss   = -logsigmoid(margin).mean()
ref = --init 权重、冻结。chosen/rejected 各自在末尾加 EOS（EOS=1，与 SFT/评测一致）。

显存：两阶段（避免 1.5B 双模型 + 优化器状态同住 80G）
------------------------------------------------------
  1) 先只加载参考模型（= --init，冻结），no_grad 把**全部** pair 的
     (ref_chosen, ref_rejected) 算好，存到 --ref-cache（默认 <out>.refcache.pt）；
  2) 释放参考模型，再加载 policy 训练。缓存存在且配置匹配时直接复用，不再加载 ref。
缓存里每对只有两个标量，训练时常驻显存的只有 policy 一份权重。

用法
----
  python ops/train/_dpo.py \
      --init /root/autodl-tmp/ckpt_v33_en/latest.pt \
      --pairs /root/autodl-tmp/quality_new_experts/v33_dpo_pairs.jsonl \
      --out /root/autodl-tmp/ckpt_v33_en/dpo_v1.pt \
      --steps 200 --batch 2 --grad-accum 4 --lr 5e-7 --beta 0.1 \
      --max-len 512 --warmup 10

参数口径
--------
  --batch      每个 micro-batch 的 pair 数；--grad-accum 个 micro-batch 做一次
               optimizer step，即每步 batch × grad-accum 对。
  --ref-batch  参考 logp 缓存的批大小（pair 数），只影响一次性预处理。
  --steps      optimizer step 数（不是 micro-batch 数）。
  --clip       梯度范数裁剪（clip_grad_norm_），<=0 关闭；默认 1.0。
  --wd         AdamW weight_decay；DPO 默认 0.0（SFT 是 0.05，这里不沿用）。
LR：线性 warmup 后 cosine 降到 lr × --min-lr-ratio。
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import random
import sys
import time

import torch
import torch.nn.functional as F

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
EOS = 1
TOK = "/root/autodl-tmp/tokenizer65k/tokenizer.json"
REF_CACHE_VERSION = 1


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load(name: str, rel: str):
    """按文件路径加载仓库里的脚本（与 _grpo.py 同一写法）。"""
    spec = importlib.util.spec_from_file_location(name, str(REPO / rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------------------------------- #
# 数据 / 编码
# --------------------------------------------------------------------------- #
def load_pairs(path: str) -> list[dict]:
    """读取 JSONL 偏好对，只保留 prompt/chosen/rejected 三个非空字符串字段。

    空行、坏 JSON、缺字段的行跳过（计数交给调用方按原始非空行数对比）。
    """
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(r, dict):
                continue
            if not all(isinstance(r.get(k), str) and r[k].strip()
                       for k in ("prompt", "chosen", "rejected")):
                continue
            rows.append({"prompt": r["prompt"], "chosen": r["chosen"],
                         "rejected": r["rejected"]})
    return rows


def encode_pair(tok, prompt: str, chosen: str, rejected: str,
                max_len: int = 512, eos: int = EOS) -> dict:
    """把一条偏好对编成 chosen / rejected 两条序列（prompt 段 label=-100）。

    · chosen、rejected 各自在末尾加 EOS；答案 token 计入 loss。
    · 总长上限 max_len：先给 prompt 留 ≥1 个 token；答案超过 max_len-1 时从右侧
      截断并保留末尾 EOS；prompt 超过剩余预算时从**左侧**截断（保留离答案最近的
      上下文，与 _orpo_from_ckpt_051.py / GRPO 的取尾口径一致）。
    · chosen / rejected 共用同一段（可能被截短的）prompt，保证两条序列可比。
    返回 dict：prompt_ids / chosen_ids / chosen_labels / rejected_ids / rejected_labels。
    """
    if max_len < 4:
        raise ValueError(f"max_len 至少 4（收到 {max_len}）")
    p = list(tok.encode(prompt).ids)
    if not p:
        raise ValueError("prompt 编码后为空")
    c = list(tok.encode(chosen).ids) + [eos]
    r = list(tok.encode(rejected).ids) + [eos]
    # 至少给 prompt 留 1 个 token → 答案上限 max_len-1；超长则右截断、EOS 补回末尾
    budget = max_len - 1
    if len(c) > budget:
        c = c[:budget]
        c[-1] = eos
    if len(r) > budget:
        r = r[:budget]
        r[-1] = eos
    p_keep = max_len - max(len(c), len(r))
    assert p_keep >= 1
    if len(p) > p_keep:
        p = p[-p_keep:]
    c_ids = p + c
    r_ids = p + r
    return {
        "prompt_ids": p,
        "chosen_ids": c_ids,
        "chosen_labels": [-100] * len(p) + c,
        "rejected_ids": r_ids,
        "rejected_labels": [-100] * len(p) + r,
    }


def collate(seqs: list[tuple[list[int], list[int]]], pad_id: int = 0):
    """[(ids, labels), ...] → (ids, labels) 右 pad；pad 位置的 label 为 -100。"""
    n = max(len(x) for x, _ in seqs)
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    lab = torch.full((len(seqs), n), -100, dtype=torch.long)
    for i, (x, y) in enumerate(seqs):
        assert len(x) == len(y)
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        lab[i, :len(y)] = torch.tensor(y, dtype=torch.long)
    return ids, lab


def _encode_chosen_rejected(tok, rows: list[dict], max_len: int):
    """一个 chunk 的 (chosen_seqs, rejected_seqs)，格式跟 collate 对齐。"""
    chosen, rejected = [], []
    for r in rows:
        e = encode_pair(tok, r["prompt"], r["chosen"], r["rejected"], max_len)
        chosen.append((e["chosen_ids"], e["chosen_labels"]))
        rejected.append((e["rejected_ids"], e["rejected_labels"]))
    return chosen, rejected


# --------------------------------------------------------------------------- #
# 模型 / logp / loss
# --------------------------------------------------------------------------- #
def build_model(init_path: str, device: str = "cuda"):
    """用 SFT 训练器的 build_from_ckpt 建模型（架构从 meta.arch_cfg + 权重形状反推）。

    返回 (model, arch_cfg)；arch_cfg 会原样写进 DPO checkpoint 的 meta.arch_cfg，
    保证 `_eval610.py build()` 能重建出同一个模型。
    """
    sft = _load("sft_from_ckpt_051", "ops/train/_sft_from_ckpt_051.py")
    model, cfg = sft.build_from_ckpt(pathlib.Path(init_path))
    model = model.to(device)
    return model, cfg


def sequence_logp_sums(model, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """每条序列的答案 logprob 之和（labels==-100 的 prompt/pad 位置不计）。

    ids: (B, T) 完整序列；labels: (B, T)，答案 token 为 id、prompt/pad 为 -100。
    因果 LM 对齐：logits[t] 预测 ids[t+1] ⇒ 用 ids[:, :-1] 与 labels[:, 1:]。
    只对答案位置做 log_softmax，避免 (B×T×V) 的 fp32 大张量。
    返回 (B,) float32（在 ids.device 上）。
    """
    if ids.dim() != 2 or labels.shape != ids.shape:
        raise ValueError(f"ids/labels 形状不对: {tuple(ids.shape)} vs {tuple(labels.shape)}")
    if ids.shape[1] < 2:
        raise ValueError("序列至少要有 2 个 token（prompt≥1 + EOS）")
    logits = model(ids[:, :-1])
    y = labels[:, 1:]
    mask = y != -100
    sel = logits[mask].float()
    tok_lp = F.log_softmax(sel, dim=-1).gather(-1, y[mask].unsqueeze(-1)).squeeze(-1)
    b, t = ids.shape
    row = torch.arange(b, device=ids.device).unsqueeze(1).expand(b, t - 1)[mask]
    sums = torch.zeros(b, dtype=torch.float32, device=ids.device)
    sums.index_add_(0, row, tok_lp)
    return sums


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor,
             beta: float = 0.1):
    """DPO loss（answer token 的 logprob **和**）。

    loss_i = -logsigmoid(beta * ((s_c - s_r) - (ref_c - ref_r)))
    返回 (loss, margin, acc)：loss 是 batch 均值；margin 是逐对的 beta×差值；
    acc = margin>0 的比例（chosen 的隐式奖励高于 rejected）。
    """
    if beta <= 0:
        raise ValueError(f"beta 必须 >0（收到 {beta}）")
    margin = beta * ((policy_chosen - policy_rejected) - (ref_chosen - ref_rejected))
    loss = -F.logsigmoid(margin).mean()
    with torch.no_grad():
        acc = (margin > 0).float().mean()
    return loss, margin, acc


def lr_at(step: int, steps: int, lr: float, warmup: int = 0,
          min_lr_ratio: float = 0.1) -> float:
    """线性 warmup → cosine 衰减到 lr×min_lr_ratio。step 从 1 开始。"""
    if steps <= 0:
        raise ValueError("steps 必须 >= 1")
    step = max(1, int(step))
    if warmup > 0 and step <= warmup:
        return float(lr) * step / float(warmup)
    prog = min(1.0, max(0.0, (step - warmup) / float(max(1, steps - warmup))))
    return float(lr) * (min_lr_ratio + (1.0 - min_lr_ratio)
                        * 0.5 * (1.0 + math.cos(math.pi * prog)))


# --------------------------------------------------------------------------- #
# 参考 logp 缓存
# --------------------------------------------------------------------------- #
def _sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pairs_fingerprint(init_path: str, pairs_path: str, tok_path: str,
                      max_len: int, eos: int = EOS) -> str:
    """参考缓存的配置指纹：pairs 内容哈希 + init/tokenizer 的路径/大小/mtime + max_len。

    init 的 6GB 权重不重算哈希（用 size+mtime_ns 足够识别替换）；pairs 文件做 sha256。
    """
    ins = pathlib.Path(init_path).stat()
    ts = pathlib.Path(tok_path).stat()
    payload = {
        "version": REF_CACHE_VERSION,
        "eos": int(eos),
        "max_len": int(max_len),
        "init": [str(pathlib.Path(init_path).resolve()), int(ins.st_size), int(ins.st_mtime_ns)],
        "pairs_sha256": _sha256_file(pairs_path),
        "tok": [str(pathlib.Path(tok_path).resolve()), int(ts.st_size), int(ts.st_mtime_ns)],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@torch.no_grad()
def compute_ref_logps(ref_model, tok, rows: list[dict], max_len: int = 512,
                      batch: int = 8, device: str = "cuda", log_fn=None):
    """一次性 no_grad 算全部 pair 的参考 (sumlogp_chosen, sumlogp_rejected)，返回 CPU float32。"""
    ref_model.eval()
    use_cuda = str(device).startswith("cuda")
    ac_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_cuda else contextlib.nullcontext
    n = len(rows)
    out_c, out_r = [], []
    t0 = time.time()
    for start in range(0, n, batch):
        chunk = rows[start:start + batch]
        chosen, rejected = _encode_chosen_rejected(tok, chunk, max_len)
        ids, lab = collate(chosen + rejected)
        ids = ids.to(device)
        lab = lab.to(device)
        with ac_ctx():
            sums = sequence_logp_sums(ref_model, ids, lab)
        b = len(chunk)
        out_c.append(sums[:b].float().cpu())
        out_r.append(sums[b:].float().cpu())
        if log_fn and (start // batch) % 20 == 0:
            done = min(n, start + batch)
            log_fn(f"  参考 logp 进度 {done}/{n} 对 · {time.time() - t0:.1f}s")
    return torch.cat(out_c), torch.cat(out_r)


def _save_ckpt(path, model, cfg: dict, a, step: int | None = None) -> None:
    """存 model-only checkpoint（+ meta.arch_cfg），先写 .tmp 再原子替换。"""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dpo = {
        "method": "dpo",
        "steps": int(a.steps), "lr": float(a.lr), "beta": float(a.beta),
        "batch": int(a.batch), "grad_accum": int(a.grad_accum),
        "max_len": int(a.max_len), "warmup": int(a.warmup),
        "clip": float(a.clip), "seed": int(a.seed),
        "pairs": int(a.n_pairs), "pairs_file": str(a.pairs), "init": str(a.init),
        "ref_cache": str(a.ref_cache_used),
    }
    if step is not None:
        dpo["step"] = int(step)
    meta = {
        "arch": cfg.get("arch", "legacy"),
        "arch_cfg": cfg,
        "tokenizer": "tok65k",
        "method": "dpo",
        "dpo": dpo,
        "posttrain": {"method": "dpo", "eos_id": EOS, "pairs": int(a.n_pairs),
                      "steps": int(a.steps), "lr": float(a.lr), "beta": float(a.beta),
                      "max_len": int(a.max_len)},
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "head": None, "meta": meta}, tmp)
    os.replace(tmp, path)


class PairSampler:
    """确定性的 epoch-shuffle 索引流（每个 epoch 覆盖全部 pair 一次，用完重洗）。"""

    def __init__(self, n: int, seed: int = 0):
        if n <= 0:
            raise ValueError("n 必须 >0")
        self.n = int(n)
        self.rng = random.Random(int(seed))
        self.order: list[int] = []
        self.pos = 0

    def next(self) -> int:
        if self.pos >= len(self.order):
            self.order = list(range(self.n))
            self.rng.shuffle(self.order)
            self.pos = 0
        i = self.order[self.pos]
        self.pos += 1
        return i

    def take(self, k: int) -> list[int]:
        return [self.next() for _ in range(int(k))]


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(
        description="DPO 偏好优化训练器（单 policy + 参考 logp 缓存；checkpoint 带 meta.arch_cfg）")
    ap.add_argument("--init", required=True, help="SFT 后的起始 checkpoint（也作为冻结参考模型）")
    ap.add_argument("--pairs", required=True, help='JSONL 偏好对：{"prompt","chosen","rejected"}')
    ap.add_argument("--out", required=True, help="最终 checkpoint 路径")
    ap.add_argument("--tok", default=TOK, help="tokenizer.json")
    ap.add_argument("--ref-cache", default="",
                    help="参考 logp 缓存路径；默认 <out>.refcache.pt；存在且配置匹配则复用")
    ap.add_argument("--rebuild-ref-cache", action="store_true",
                    help="忽略已有参考缓存，重新加载参考模型计算")
    ap.add_argument("--steps", type=int, default=200, help="optimizer step 数")
    ap.add_argument("--batch", type=int, default=2, help="每 micro-batch 的 pair 数")
    ap.add_argument("--grad-accum", type=int, default=4, help="梯度累积的 micro-batch 数")
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--beta", type=float, default=0.1, help="DPO beta（温度）")
    ap.add_argument("--max-len", type=int, default=512, help="prompt+answer 总长上限（含 EOS）")
    ap.add_argument("--warmup", type=int, default=10, help="线性 warmup 步数")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="cosine 末端 lr/lr 比例")
    ap.add_argument("--clip", type=float, default=1.0, help="梯度范数裁剪；<=0 关闭")
    ap.add_argument("--wd", type=float, default=0.0, help="AdamW weight_decay")
    ap.add_argument("--ref-batch", type=int, default=8, help="参考 logp 缓存的批大小（pair 数）")
    ap.add_argument("--save-every", type=int, default=100, help="每 N 步存 <out>.stepN.pt；0=只存结尾")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    # ---- 参数校验 ----
    if a.steps < 1:
        raise SystemExit("--steps 必须 >= 1")
    if a.batch < 1 or a.grad_accum < 1:
        raise SystemExit("--batch / --grad-accum 必须 >= 1")
    if a.beta <= 0:
        raise SystemExit("--beta 必须 > 0")
    if a.max_len < 4:
        raise SystemExit("--max-len 至少 4")
    if a.ref_batch < 1:
        raise SystemExit("--ref-batch 必须 >= 1")
    if a.warmup < 0:
        raise SystemExit("--warmup 不能为负")
    use_cuda = str(a.device).startswith("cuda")
    if use_cuda and not torch.cuda.is_available():
        raise SystemExit("--device 是 cuda 但没有可用 GPU")
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(a.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    ac_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_cuda else contextlib.nullcontext

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)

    # ---- 数据：读 + 逐条试编（空 prompt 等编不出来的先剔掉，保证缓存下标稳定） ----
    raw = load_pairs(a.pairs)
    if not raw:
        raise SystemExit(f"没有可用的偏好对：{a.pairs}")
    rows, dropped = [], 0
    for r in raw:
        try:
            encode_pair(tok, r["prompt"], r["chosen"], r["rejected"], a.max_len)
        except ValueError:
            dropped += 1
            continue
        rows.append(r)
    if not rows:
        raise SystemExit("全部偏好对都编码失败（检查 prompt/chosen/rejected 与 tokenizer）")
    a.n_pairs = len(rows)
    log(f"DPO 偏好对 {len(rows):,} 条" + (f"（剔除 {dropped} 条编不出的）" if dropped else "")
        + f" · steps {a.steps} · batch {a.batch} × grad_accum {a.grad_accum} = "
          f"{a.batch * a.grad_accum} 对/步 · max_len {a.max_len} · lr {a.lr:g} · beta {a.beta:g} · seed {a.seed}")

    # ---- 阶段一：参考 logp 缓存 ----
    fp = pairs_fingerprint(a.init, a.pairs, a.tok, a.max_len, EOS)
    cache_path = pathlib.Path(a.ref_cache) if a.ref_cache else pathlib.Path(str(a.out) + ".refcache.pt")
    a.ref_cache_used = str(cache_path)
    ref_c = ref_r = None
    if cache_path.exists() and not a.rebuild_ref_cache:
        try:
            ck = torch.load(cache_path, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"读取参考缓存失败：{cache_path}（{e!r}）；删除它或加 --rebuild-ref-cache")
        ok = (isinstance(ck, dict) and ck.get("version") == REF_CACHE_VERSION
              and ck.get("fingerprint") == fp
              and torch.is_tensor(ck.get("logp_chosen")) and torch.is_tensor(ck.get("logp_rejected"))
              and ck["logp_chosen"].numel() == len(rows) and ck["logp_rejected"].numel() == len(rows))
        if not ok:
            raise SystemExit(
                f"参考缓存与当前配置不匹配：{cache_path}\n"
                f"  缓存 version={ck.get('version') if isinstance(ck, dict) else '?'} "
                f"fingerprint={ck.get('fingerprint') if isinstance(ck, dict) else '?'} · 当前 {fp}（{len(rows)} 对）\n"
                f"  改过 --init/--pairs/--tok/--max-len 后请换 --ref-cache 路径、删除旧文件或加 --rebuild-ref-cache 重算。")
        ref_c = ck["logp_chosen"].float().cpu()
        ref_r = ck["logp_rejected"].float().cpu()
        if not (torch.isfinite(ref_c).all() and torch.isfinite(ref_r).all()):
            raise SystemExit(f"参考缓存含非有限值：{cache_path}；加 --rebuild-ref-cache 重算")
        log(f"参考 logp 缓存：复用 {cache_path}（{len(rows)} 对，fingerprint {fp}，不加载参考模型）")
    else:
        log(f"参考 logp 缓存：新建（{cache_path}；参考模型 = init，no_grad，{a.ref_batch} 对/批，fingerprint {fp}）")
        ref_model, _ref_cfg = build_model(a.init, a.device)
        for p in ref_model.parameters():
            p.requires_grad_(False)
        ref_model.eval()
        t_ref = time.time()
        ref_c, ref_r = compute_ref_logps(ref_model, tok, rows, a.max_len, a.ref_batch, a.device, log)
        ref_peak = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0
        del ref_model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        torch.save({"version": REF_CACHE_VERSION, "fingerprint": fp,
                    "meta": {"init": str(a.init), "pairs": str(a.pairs), "tok": str(a.tok),
                             "max_len": int(a.max_len), "eos": EOS, "n_pairs": len(rows)},
                    "logp_chosen": ref_c, "logp_rejected": ref_r}, tmp)
        os.replace(tmp, cache_path)
        log(f"参考 logp 缓存已存 {cache_path}（{time.time() - t_ref:.1f}s · 参考模型显存 peak {ref_peak:.1f}G · "
            f"mean ref_c {ref_c.mean():.3f} · mean ref_r {ref_r.mean():.3f}）")

    # ---- 阶段二：只加载 policy 训练 ----
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    policy, cfg = build_model(a.init, a.device)
    policy.train()
    n_total = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    log(f"policy 已加载：{n_train:,} 可训练 / {n_total:,} 参数 · arch={cfg.get('arch')} "
        f"d={cfg.get('d')} L={cfg.get('layers')} heads={cfg.get('heads')} tie={cfg.get('tie')}")

    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=a.wd, fused=use_cuda)
    sampler = PairSampler(len(rows), a.seed)
    ref_c_dev = ref_c.to(a.device)
    ref_r_dev = ref_r.to(a.device)
    eff_batch = a.batch * a.grad_accum
    t0 = time.time()
    for step in range(1, a.steps + 1):
        lr = lr_at(step, a.steps, a.lr, a.warmup, a.min_lr_ratio)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        st = {"loss": 0.0, "margin": 0.0, "acc": 0.0, "lp_c": 0.0, "lp_r": 0.0, "n": 0}
        for _ in range(a.grad_accum):
            idxs = sampler.take(a.batch)
            chosen, rejected = _encode_chosen_rejected(tok, [rows[i] for i in idxs], a.max_len)
            ids, lab = collate(chosen + rejected)
            ids = ids.to(a.device)
            lab = lab.to(a.device)
            idx_t = torch.tensor(idxs, dtype=torch.long, device=a.device)
            with ac_ctx():
                sums = sequence_logp_sums(policy, ids, lab)
                b = len(idxs)
                pc, pr = sums[:b], sums[b:]
                loss, margin, acc = dpo_loss(pc, pr, ref_c_dev[idx_t], ref_r_dev[idx_t], a.beta)
            if not torch.isfinite(loss):
                raise SystemExit(f"step {step}: loss 非有限（{loss.item()}）——中止，未保存 checkpoint")
            (loss / a.grad_accum).backward()
            nb = b
            st["loss"] += float(loss.detach()) * nb
            st["margin"] += float(margin.detach().mean()) * nb
            st["acc"] += float(acc.detach()) * nb
            st["lp_c"] += float(pc.detach().mean()) * nb
            st["lp_r"] += float(pr.detach().mean()) * nb
            st["n"] += nb
        n_acc = max(st["n"], 1)
        if a.clip > 0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), a.clip))
            if not math.isfinite(gnorm):
                raise SystemExit(f"step {step}: 梯度范数非有限（{gnorm}）——中止，未保存 checkpoint")
        else:
            gnorm = 0.0
        opt.step()
        if step % a.log_every == 0 or step == a.steps:
            el = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 1e9 if use_cuda else 0.0
            log(f"  step {step}/{a.steps} · loss {st['loss'] / n_acc:.4f} · margin {st['margin'] / n_acc:+.4f} "
                f"· acc {st['acc'] / n_acc:.3f} · lp_c {st['lp_c'] / n_acc:.3f} · lp_r {st['lp_r'] / n_acc:.3f} "
                f"· gnorm {gnorm:.3f} · lr {lr:.2e} · {el / max(step, 1):.1f}s/步 · 显存 {mem:.1f}G")
        if a.save_every and step % a.save_every == 0 and step != a.steps:
            snap = pathlib.Path(f"{a.out}.step{step}.pt")
            _save_ckpt(snap, policy, cfg, a, step=step)
            log(f"  [轨迹] 存点 {snap.name}（{snap.stat().st_size / 1e9:.2f} GB）")

    out = pathlib.Path(a.out)
    _save_ckpt(out, policy, cfg, a)
    log(f"已存 {out}（{out.stat().st_size / 1e9:.2f} GB · meta.arch_cfg 已写入）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
