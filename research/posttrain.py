"""后训练三阶段：继续预训练 / SFT / DPO —— 以及**同一个评价面板**。

三件事的目的不是「让它变好」，是量清楚**每一段买到什么**：

============  ============================  ==========================================
阶段           机制                          预期买到
============  ============================  ==========================================
CPT           同格式喂新语料（8 域含代码）    **知识**（以及一点灾难性遗忘的风险）
SFT           指令-回答对，prompt 段不计损失 **格式**，不是知识
DPO           偏好对（chosen 真、rejected 流畅但错）  **倾向**：少废话/更保守，前提是有知识
============  ============================  ==========================================

评价面板三条（全部机械可判，**跑之前定好**）：

* ``format`` —— 格式合规率：答段非空、且没有把题干复述一遍；
* ``cloze`` —— 填空逐字准确率：**留出集**上挖空 → 贪心补齐 → 与原文逐字比对。
  两个口径各报一次（``raw`` 只给带空的原文，``instruct`` 给 SFT 模板），
  否则「SFT 之后准确率涨了」分不清是学到了知识还是学会了模板；
* ``bpb`` —— 留出集 BPB：确认没有把语言模型弄坏。

三个实现细节会决定结论，全部在代码里显式说明（也都是本项目踩过的同类坑）：

1. **prompt 段必须 masked（labels = -100）。** 不 mask 的话损失被题干主导，
   模型学会的是「复述问题」，而格式合规率会好看得离谱。
2. **DPO 必须以 policy == reference 时损失恰为 log 2 为准。** 这是唯一能一眼验证
   实现对不对的恒等式（margin ≡ 0 ⇒ −log σ(0) = log 2），测试里钉住了。
3. **基座没有 EOS。** byte/char/bpe 的词表里只有 `<unk>`/`<pad>`，预训练从未把
   句子结束当目标 —— 所以 SFT 学不会「说到哪停」。这一点会直接体现在格式合规率上，
   是会写进结论的约束，不是可以忽略的细节。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import pathlib
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402
import statistics as st  # noqa: E402

from research.posttrain_data import (  # noqa: E402
    BLANK,
    to_multiple_choice,
)

IGNORE = -100


# ---- 载入与保存 ----
def load_ckpt(path, device="cpu") -> tuple[GPT, dict]:
    #: ⚠️ torch>=2.6 的 `weights_only=True` 会因为 checkpoint 里带了
    #: `torch.torch_version.TorchVersion` 这种元数据对象而直接抛错（我们自己的 ckpt 就中招）。
    #: 先按安全模式试，失败再退回 `weights_only=False` —— 只读自己产的 checkpoint，可控。
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        raw = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**raw["config"]))
    model.load_state_dict(raw["model"], strict=True)
    model.to(device)
    return model, dict(raw.get("meta") or {})


def save_ckpt(model: GPT, meta: dict, out: pathlib.Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "config": {k: getattr(model.config, k) for k in
                           ("vocab_size", "n_layer", "n_head", "n_embd", "block_size",
                            "dropout")},
                "meta": meta}, out)


def _autocast(device: str, amp: str):
    """bf16 autocast（只在 CUDA 上生效）。

    为什么必须加：**fp32 在 A800 上吃的是非张量核算力**（峰值约 19.5 TFLOPS）。
    实测后训练的循环跑到 16 TFLOPS —— 也就是说 fp32 已经**打满**了，再加 batch、
    再加卡都没用，而这一档算力只有 bf16 张量核的 1/16。加上 autocast 之后同一份
    工作从 2.3 小时降到二十几分钟。

    ⚠️ 它改变数值（累加精度），所以**不能**用在分词器对比那条线上 —— 那里的
    BPB 差在 0.02 量级，换个 dtype 就能把它淹掉。后训练这条线比的是「面板指标
    前后怎么动」，量级在 0.1–1.0，换个 dtype 不影响结论。
    """
    if str(device).startswith("cuda") and amp in ("bf16", "auto"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def lr_at(step: int, total: int, base: float, warmup: int, min_ratio: float = 0.1) -> float:
    """warmup + cosine。与 ``research/runner.py`` 同一条曲线 —— 换一条会让「同一 LR
    预算下」这个前提悄悄失效，而两边看起来都「在正常下降」。"""
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


# ---- 阶段一：继续预训练 ----
def run_cpt(model: GPT, tokens: torch.Tensor, *, steps: int, batch: int, seq_len: int,
            lr: float, warmup: int, device: str, amp: str = "bf16",
            log_every: int = 50) -> dict:
    """同格式继续预训练。语料由调用方给（已经 tokenize 过的 ``uint16`` 流）。"""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    data = tokens.long()
    n = len(data) - seq_len - 1
    losses = []
    t0 = time.time()
    for step in range(steps):
        ix = torch.randint(0, n, (batch,))
        x = torch.stack([data[i:i + seq_len] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + 1 + seq_len] for i in ix]).to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        with _autocast(device, amp):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print(f"    cpt step {step + 1}/{steps} loss {sum(losses[-log_every:]) / log_every:.4f}"
                  f"  lr {lr_at(step, steps, lr, warmup):.2e}", flush=True)
    return {"stage": "cpt", "steps": steps,
            "first_loss": sum(losses[:10]) / max(1, len(losses[:10])),
            "final_loss": sum(losses[-20:]) / max(1, len(losses[-20:])),
            "wall_s": round(time.time() - t0, 1)}


# ---- 阶段二：SFT（prompt 段不计损失） ----
def encode_sft(pairs: list[dict], bundle, seq_len: int) -> list[tuple[list[int], int]]:
    """``[(ids, prompt_len), ...]``：``prompt_len`` 之前的 token 不计损失。

    ⚠️ 这就是那个**静默 bug 的所在地**。不 mask 的话损失里混进了「把问题复述一遍」，
    而它在短 SFT 里占绝对多数：模型会先学会抄题干，格式合规率看着漂亮，
    实际上一问一答的能力一点没长。
    """
    out = []
    for p in pairs:
        a = bundle.encode(p["prompt"])
        b = bundle.encode(p["answer"])
        ids = a + b
        if len(ids) < 3:
            continue
        out.append((ids[:seq_len + 1], min(len(a), seq_len)))
    return out


def run_sft(model: GPT, pairs: list[dict], bundle, *, steps: int, batch: int, seq_len: int,
            lr: float, warmup: int, device: str, amp: str = "bf16",
            log_every: int = 50) -> dict:
    enc = encode_sft(pairs, bundle, seq_len)
    if not enc:
        raise ValueError("SFT 数据为空（检查 pair 是否含 prompt/answer 两段）")
    rng = random.Random(0)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    pad = 0                                  # <unk> 在 byte/char 词表里恒为 0
    losses = []
    t0 = time.time()
    for step in range(steps):
        picks = [enc[rng.randrange(len(enc))] for _ in range(batch)]
        width = max(len(i) for i, _ in picks)
        x = torch.full((batch, width - 1), pad, dtype=torch.long)
        y = torch.full((batch, width - 1), IGNORE, dtype=torch.long)
        for r, (ids, plen) in enumerate(picks):
            t = torch.tensor(ids, dtype=torch.long)
            x[r, :len(ids) - 1] = t[:-1]
            y[r, :len(ids) - 1] = t[1:]
            # 位置 i 的 logits 预测 token i+1 ⇒ 只有 **prompt 之后的**目标参与损失
            y[r, :max(0, plen - 1)] = IGNORE
        x, y = x.to(device), y.to(device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        with _autocast(device, amp):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(),
                                   y.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if log_every and (step + 1) % log_every == 0:
            print(f"    sft step {step + 1}/{steps} loss {sum(losses[-log_every:]) / log_every:.4f}",
                  flush=True)
    return {"stage": "sft", "steps": steps, "n_pairs": len(pairs),
            "final_loss": sum(losses[-20:]) / max(1, len(losses[-20:])),
            "wall_s": round(time.time() - t0, 1)}


# ---- 阶段三：DPO ----
def _seq_logp(model: GPT, ids: list[int], plen: int, device: str,
              amp: str = "bf16") -> torch.Tensor:
    """给定 prompt，**答案段**的对数概率之和（不含 prompt 段）。"""
    t = torch.tensor([ids], dtype=torch.long, device=device)
    with _autocast(device, amp):
        logits, _ = model(t[:, :-1])
    logp = F.log_softmax(logits[0].float(), dim=-1)
    tgt = t[0, 1:]
    tok = logp[torch.arange(tgt.numel()), tgt]
    return tok[max(0, plen - 1):].sum()


def dpo_loss(policy: GPT, ref: GPT, prompt_ids: list[int], chosen_ids: list[int],
             rejected_ids: list[int], beta: float, device: str,
             amp: str = "bf16") -> torch.Tensor:
    """标准 DPO。

    ⚠️ 恒等式（测试里钉住的）：当 ``policy`` 与 ``ref`` **同一组权重**时，
    margin ≡ 0 ⇒ loss = −log σ(0) = **log 2**。任何把 prompt 段算进 log-prob、
    或者 chosen/rejected 串了位置、或者 sigmoid 写反的实现，都会在这一条上现形 ——
    它比「损失在下降」这种观察强得多（下降的错实现多得是）。
    """
    p_c = _seq_logp(policy, prompt_ids + chosen_ids, len(prompt_ids), device, amp)
    p_r = _seq_logp(policy, prompt_ids + rejected_ids, len(prompt_ids), device, amp)
    with torch.no_grad():
        q_c = _seq_logp(ref, prompt_ids + chosen_ids, len(prompt_ids), device, amp)
        q_r = _seq_logp(ref, prompt_ids + rejected_ids, len(prompt_ids), device, amp)
    margin = beta * ((p_c - p_r) - (q_c - q_r))
    return -F.logsigmoid(margin)


def run_dpo(model: GPT, pairs: list[dict], bundle, *, steps: int, batch: int, seq_len: int,
            lr: float, beta: float, device: str, amp: str = "bf16",
            log_every: int = 25) -> dict:
    ref = GPT(model.config)
    ref.load_state_dict(model.state_dict())
    ref.eval().to(device)
    for p in ref.parameters():
        p.requires_grad_(False)

    enc = []
    for p in pairs:
        pr = bundle.encode(p["prompt"])[: max(1, seq_len // 2)]
        c = bundle.encode(p["chosen"])[: seq_len // 2]
        r = bundle.encode(p["rejected"])[: seq_len // 2]
        if pr and c and r:
            enc.append((pr, c, r))
    if not enc:
        raise ValueError("DPO 数据为空")

    rng = random.Random(0)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    losses, margins = [], []
    t0 = time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup=max(1, steps // 20))
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(batch):
            pr, c, r = enc[rng.randrange(len(enc))]
            loss = dpo_loss(model, ref, pr, c, r, beta, device, amp)
            (loss / batch).backward()
            total += float(loss)
            margins.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(total / batch)
        if log_every and (step + 1) % log_every == 0:
            print(f"    dpo step {step + 1}/{steps} loss {sum(losses[-log_every:]) / log_every:.4f}"
                  f"  (log2 = {math.log(2):.4f} 是「偏好没学会」的基准)", flush=True)
    return {"stage": "dpo", "steps": steps, "beta": beta, "n_pairs": len(pairs),
            "final_loss": sum(losses[-10:]) / max(1, len(losses[-10:])),
            "wall_s": round(time.time() - t0, 1)}


# ---- 评价面板 ----
_SFT_TEMPLATE = "请补全下面这句话。\n{body}\n答："
_ANSWER_RE = re.compile(r"[^\n。！？]{1,80}")
_SENT_TAIL = "。！？…"


def has_repetition(text: str, n: int = 6) -> bool:
    """检测 6-gram 复读。

    为什么这是一条**指标**而不是花絮：基座的贪心输出会整段复读
    （实测 ``'“我们的国体，不是我们的国体，不是我们的国体，不'``），而那是**解码层**
    的退化，不是知识问题。三个后训练阶段都不应该被算作「修好了它」——
    把它单列出来，才能一眼看出某个阶段的「提升」是不是只是复读变少了。
    """
    t = text.strip()
    if len(t) < 2 * n:
        return False
    grams = [t[i:i + n] for i in range(len(t) - n + 1)]
    return len(set(grams)) < len(grams)


def format_compliance(text: str, ref_answer: str) -> bool:
    """格式合规：给出了一段**非空**的答案，且**在那之后停下了**。

    ⚠️ 判据必须是「整段续写」而不是「第一句」—— 第一版只取首句，于是基座那种
    「首句短、后面继续胡扯」的输出被判成合规，合规率对基座就是 0.86，量不出
    任何东西（实测：基座 0.89 / SFT 之后要涨到哪里才算涨？没人知道）。
    现在的判据是：首段非空、**整段以句末标点收尾**（= 模型自己停住了）、
    且长度不超过参考答案的 3 倍（挡住无限复读）。
    """
    t = text.strip()
    if not t:
        return False
    seg = _ANSWER_RE.search(t)
    if not seg or not seg.group(0).strip():
        return False
    if len(t) > max(8, 3 * len(ref_answer)):
        return False
    if t[-1] not in _SENT_TAIL:
        return False
    return "请补全" not in t and "填空" not in t


@torch.no_grad()
def generate_greedy(model: GPT, ids: list[int], n: int, device: str) -> list[int]:
    """贪心续写。

    ⚠️ prompt 比 ``block_size`` 长时必须**从左边截**（保留最靠近答案的尾部）：
    本项目模型的 ``forward`` 里有一句 ``assert T <= block_size``，不截就是当场炸 ——
    而炸的位置在生成阶段，看起来像「数据太长」，与「忘记截断」毫无关系。
    从右边截更糟：会把「空」所在的那一段切掉，题目就没了。
    """
    model.eval()
    budget = max(1, model.config.block_size - n)
    if len(ids) > budget:
        ids = ids[-budget:]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out: list[int] = []
    past = None
    for _ in range(n):
        logits, past = model(x if past is None else x[:, -1:], past)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], device=device)], dim=1)
        if x.size(1) > model.config.block_size:
            x, past = x[:, -model.config.block_size:], None
    return out


def mc_accuracy(model: GPT, bundle, items: list[dict], *, device: str = "cpu",
                amp: str = "bf16", n_distractors: int = 3, seed: int = 0) -> dict:
    """**判别式**知识度量：N 选 1，按候选的**长度归一化对数概率**打分。

    为什么不能用生成式准确率当知识指标：实测挖 6 个连续汉字再要求逐字复现，
    四个阶段（基座 / CPT / SFT / DPO）**全是 0.00** —— 尺子在地板上，读不出差异。
    判别式提问只要求「选对」，对弱模型有分辨力。

    三个量一起报：
      * ``mc_acc``：命中率（随机基线 = 1/(1+n_distractors) = 0.25）；
      * ``mc_rank``：真答案的平均名次（1.0 = 永远第一，2.5 = 纯随机）—— 比 0/1 命中率
        细：弱模型即使没选对，也可能把真答案排得靠前；
      * ``mc_mrr``：平均倒数名次。

    ⚠️ 打分必须**长度归一化**（sum logp ÷ 候选长度）。不归一化的话长候选天然拿更负的
    总分，模型会系统性偏好短候选 —— 而干扰项是配过长度的，那等于把「长度」这个与
    知识无关的量塞进了分数。
    """
    mc = to_multiple_choice(items, n_distractors=n_distractors, seed=seed)
    if not mc:
        return {"mc_n": 0, "mc_acc": float("nan"), "mc_rank": float("nan"),
                "mc_mrr": float("nan")}
    hits = 0
    ranks: list[int] = []
    for it in mc:
        pr = bundle.encode(it["prompt"].replace(BLANK, "____"))
        scores = []
        for cand in it["candidates"]:
            cids = bundle.encode(cand)
            if not cids:
                scores.append(float("-inf"))
                continue
            scores.append(float(_seq_logp(model, pr + cids, len(pr), device, amp))
                          / len(cids))
        order = sorted(range(len(scores)), key=lambda k: -scores[k])
        r = order.index(it["correct_index"]) + 1
        ranks.append(r)
        hits += int(r == 1)
    return {"mc_n": len(mc), "mc_acc": hits / len(mc),
            "mc_rank": st.fmean(ranks), "mc_mrr": st.fmean([1.0 / r for r in ranks])}


def evaluate_panel(model: GPT, bundle, items: list[dict], val_tokens: torch.Tensor | None,
                   *, device: str = "cpu", max_new: int = 24,
                   show: int = 0) -> dict:
    """三条指标一次算完。两个填空口径各报一次（见模块 docstring）。"""
    out: dict = {"n_items": len(items)}
    shown = 0
    for style in ("raw", "instruct"):
        exact = partial = 0
        compliant = repeated = 0
        for it in items:
            body = it["prompt"].replace(BLANK, "____")
            text = body if style == "raw" else _SFT_TEMPLATE.format(body=body)
            ids = bundle.encode(text)
            gen = generate_greedy(model, ids, max_new, device)
            ans = bundle.decode(gen)
            if format_compliance(ans, it["answer"]):
                compliant += 1
            if has_repetition(ans):
                repeated += 1
            seg = _ANSWER_RE.search(ans.strip())
            seg = seg.group(0).strip() if seg else ""
            if seg == it["answer"].strip():
                exact += 1
            if seg and it["answer"].strip().startswith(seg[:4]):
                partial += 1
            if show and shown < show:
                shown += 1
                print(f"    [{style}] 题 …{body[-40:]!r}\n"
                      f"          答案应为 {it['answer']!r}\n"
                      f"          模型续写 {ans[:80]!r}")
        out[f"format_{style}"] = compliant / max(1, len(items))
        out[f"repeated_{style}"] = repeated / max(1, len(items))
        out[f"cloze_exact_{style}"] = exact / max(1, len(items))
        out[f"cloze_prefix4_{style}"] = partial / max(1, len(items))
    if items:
        out |= mc_accuracy(model, bundle, items, device=device, amp="off")

    if val_tokens is not None:
        model.eval()
        data = val_tokens.long()
        # ⚠️ 窗口长度不能写死 1024：`forward` 里有 ``assert T <= block_size``，
        #    小模型的 block_size 可能是 128。写死的话只有「正好是 L 档」时才不炸 ——
        #    而那种「恰好对了」的实现，换个规模就会以一个与窗口长度毫无关系的报错死掉。
        seq = min(1024, int(model.config.block_size))
        n_win = max(1, min(16, len(data) // max(1, seq)))
        # ⚠️ 字节表必须与目标 token **同设备**才算得出分母：`byte_lengths()` 返回 CPU
        #    张量而 y 在 cuda ⇒ index_select 报错。这是「CPU 上永不出现、一上 GPU 就
        #    全灭」的一类 bug（14 个 CPU 测试碰不到），所以修法是显式搬设备。
        bt = bundle.byte_lengths().to(device)
        nll = nbytes = 0.0
        for w in range(n_win):
            s = (len(data) // n_win) * w
            x = data[s:s + seq][None, :].to(device)
            y = data[s + 1:s + 1 + seq][None, :].to(device)
            logits, _ = model(x)
            nll += float(F.cross_entropy(logits[0], y[0], reduction="sum").detach())
            nbytes += float(bt[y[0]].sum())
        out["val_bpb"] = (nll / math.log(2)) / max(1.0, nbytes)
    return out


# ---- CLI ----
def comparison_table(reports: list[dict]) -> str:
    """把各阶段的报告汇成一张表 —— 「每一段买到什么」的成品。

    四条指标一起看才有意义，单独任何一条都能骗人：

    * ``format`` 涨而 ``cloze`` 不动 ⇒ 买到的是**壳**（SFT 的预期结果）；
    * ``cloze`` 涨而 ``format`` 不动 ⇒ 买到的是**知识**（CPT 的预期结果）；
    * ``repeated`` 降 ⇒ 只是解码退化被压住了，别记成「变聪明了」；
    * ``val_bpb`` 涨（变差）⇒ 灾难性遗忘，别的数字再好也要先报这一条。
    """
    keys = ("format_raw", "cloze_exact_raw", "mc_acc", "mc_rank", "mc_mrr",
            "format_instruct", "cloze_exact_instruct", "repeated_instruct", "val_bpb")
    L = ["| 阶段 | " + " | ".join(k.replace("_", " ") for k in keys) + " |",
         "|---" + "|---:" * len(keys) + "|"]
    for r in reports:
        p = r.get("panel")
        if not p:
            L.append(f"| {r.get('stage')} | " + " | ".join(["（没跑面板）"] * len(keys)) + " |")
            continue
        cells = []
        for k in keys:
            v = p.get(k)
            if v is None:
                cells.append("—")
            elif k in ("val_bpb", "mc_rank"):
                cells.append(f"{v:.4f}" if k == "val_bpb" else f"{v:.2f}")
            else:
                cells.append(f"{v:.2f}")
        L.append(f"| {r.get('init', '?')} → {r.get('stage')} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def _cmd_report(paths: list[str]) -> int:
    reports = [json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in paths]
    print(comparison_table(reports))
    return 0


def main() -> int:
    enable_utf8_output()
    import json as _json  # noqa: F401

    from research.qualitative import resolve_checkpoint  # 复用「按文件名找回本地副本」
    from research.sample import resolve_tokenizer

    p = argparse.ArgumentParser(description="后训练三阶段（CPT / SFT / DPO）+ 评价面板")
    p.add_argument("stage", choices=["cpt", "sft", "dpo", "eval", "report"])
    p.add_argument("--init", required=False, help="起始 checkpoint（路径或文件名）")
    p.add_argument("--out", required=False, help="输出 checkpoint")
    p.add_argument("--reports", nargs="*", default=[],
                   help="report 子命令：要汇总的 *.report.json")
    p.add_argument("--report", default=None, help="指标 JSON（默认与 --out 同名 .json）")
    p.add_argument("--data", default=None, help="SFT/DPO 的 pair JSON（posttrain_data 产出）")
    p.add_argument("--corpus", default=None, help="CPT 的目录语料（含 tokenize 产物）")
    p.add_argument("--corpus-for-eval", default=None,
                   help="评测 BPB 读哪份语料的 val（默认与 --corpus 相同）。"
                        "CPT 在 md-mix 上训、但要量「有没有忘掉 wiki」时用它")
    p.add_argument("--eval-tokenized-name", default=None,
                   help="评测语料的 tokenize 产物名（默认与 --tokenized-name 相同）。"
                        "训练语料与评测语料常常不是同一份，名字也就不同")
    p.add_argument("--tokenized-name", default=None,
                   help="**显式指定** tokenize 产物的名字。默认按 meta 解析，"
                        "而当语料自带有同名分词器时（md-mix 也有 char-pad32000）"
                        "会静默选到另一套 id 空间 —— 用错不报错，只是每个 token 都错位")
    p.add_argument("--val-split", default="val", help="CPT 用哪个 split 之外的流做评测")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--amp", choices=["bf16", "off"], default="bf16",
                   help="CUDA 上的 bf16 autocast。**不要在分词器对比线上用** —— "
                        "那条线的 BPB 差只有 0.02 量级，换个 dtype 就能淹掉它")
    p.add_argument("--eval-items", default=None, help="留出集填空 JSON（评价面板用）")
    p.add_argument("--show", type=int, default=0,
                   help="打印前 N 条模型的真实续写（用来校准判据，不是给人看的成品）")
    args = p.parse_args()

    if args.stage == "report":
        if not args.reports:
            raise SystemExit("report 需要 --reports a.report.json b.report.json …")
        return _cmd_report(args.reports)

    if not args.init or not args.out:
        raise SystemExit(f"{args.stage} 需要 --init 与 --out")

    ck = resolve_checkpoint(args.init)
    if ck is None:
        raise SystemExit(f"找不到起始 checkpoint：{args.init}")
    model, meta = load_ckpt(ck, args.device)
    bundle = resolve_tokenizer(meta)
    print(f"起始 {ck.name}  变体={meta.get('variant')}  分词器={bundle.family}"
          f"（{bundle.vocab_size:,}）  参数量 {model.num_params():,}")

    report: dict = {"init": ck.name, "stage": args.stage}

    if args.stage == "cpt":
        if not args.corpus:
            raise SystemExit("CPT 需要 --corpus")
        from data.pipeline import TokenizedCorpus
        from research.eval_windows import tokenizer_dir_name

        # ⚠️ 名字必须能**显式指定**。默认按 meta 解析在「语料自带同名分词器」时会静默
        #    选错：md-mix 自己也有 `char-pad32000`，而它的 id 空间与 checkpoint 的词表
        #    不同 —— 用错不报错，只是每个 token 都错位，损失停在「随机猜」附近。
        name = args.tokenized_name or tokenizer_dir_name(meta, args.corpus)
        tc = TokenizedCorpus(args.corpus, name)
        train = tc.load_dtype("train")
        print(f"  CPT 语料 {args.corpus} / 产物 {name}：{int(train.numel()):,} token")
        report |= run_cpt(model, train, steps=args.steps, batch=args.batch,
                          seq_len=args.seq_len, lr=args.lr, warmup=args.warmup,
                          device=args.device, amp=args.amp)
        meta = {**meta, "posttrain": report}

    elif args.stage in ("sft", "dpo"):
        if not args.data:
            raise SystemExit(f"{args.stage.upper()} 需要 --data")
        pairs = json.loads(pathlib.Path(args.data).read_text(encoding="utf-8"))[args.stage]
        print(f"  {args.stage.upper()} 数据 {len(pairs)} 条")
        if args.stage == "sft":
            report |= run_sft(model, pairs, bundle, steps=args.steps, batch=args.batch,
                              seq_len=args.seq_len, lr=args.lr, warmup=args.warmup,
                              device=args.device, amp=args.amp)
        else:
            report |= run_dpo(model, pairs, bundle, steps=args.steps, batch=args.batch,
                              seq_len=args.seq_len, lr=args.lr, beta=args.beta,
                              device=args.device, amp=args.amp)
        meta = {**meta, "posttrain": report}

    # ⚠️ **先存 checkpoint，再跑面板。** 面板是评测，评测出任何问题都不该让训练白跑
    #    —— 实测：CPT 训了 15 分钟，面板里的一个 KeyError 直接把它丢了。
    if args.stage != "eval":
        save_ckpt(model, meta, pathlib.Path(args.out))
        print(f"  已存 {args.out}")

    # 评价面板：每个阶段都跑（这样「每一段买到什么」是同一把尺子量的）
    if args.eval_items:
        items = json.loads(pathlib.Path(args.eval_items).read_text(encoding="utf-8"))["cloze"]
        val_tokens = None
        # 评测读哪份语料的 val：CPT 在 md-mix 上训，但「有没有忘掉 wiki」要在
        # wiki 的留出集上量 —— 所以这两个可以不是同一份语料。
        eval_corpus = args.corpus_for_eval or args.corpus
        if eval_corpus:
            from data.pipeline import TokenizedCorpus
            from research.eval_windows import tokenizer_dir_name

            ev_name = (args.eval_tokenized_name
                       or (args.tokenized_name if eval_corpus == args.corpus else None)
                       or tokenizer_dir_name(meta, eval_corpus))
            val_tokens = TokenizedCorpus(eval_corpus, ev_name).load_dtype(args.val_split)
        print(f"  评价面板：{len(items)} 条填空 …")
        report["panel"] = evaluate_panel(model, bundle, items, val_tokens,
                                         device=args.device, show=args.show)
        print("  " + json.dumps(report["panel"], ensure_ascii=False))

    rp = pathlib.Path(args.report or (args.out + ".report.json"))
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  指标 → {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
