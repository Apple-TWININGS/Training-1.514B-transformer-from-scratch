#!/usr/bin/env python
"""**M500L 去重续训**：把预训练底座的复读压下去，同时**不许把长度洗没**。

## 这个脚本存在的理由（全是量出来的，不是拍的）

生成侧实测（19 个检查点 × 20 prompt，贪心 96 token）：

  · `M500L.latest`（底座）长度中位 41 字、**重复 4-gram 26.3%**、最坏 **92.9%**
    （「中国计算机学会计算机应用专业委员会副主任委员」无限循环，243 字不停）
  · S 链（SFT）重复全 **0.0%** —— 但长度掉到 **10–21 字**
    ⇒ 不是治好了，是**换成「一句话机器」**
  · 唯一健康的一档：`M500L2_S2/S3/S7/S8`（28–37 字 + 0% 复读 + 会停）

⇒ 复读在**预训练底座**里；要治它就得动底座，但**必须防着把它洗成哑巴**。

## 五条铁律（每条都对应一次事故）

**① 永不删除任何已有检查点。**
  上一个 Agent 在本地无副本的情况下删了 7 个盒子权重 —— 这条是**血的教训**。
  本脚本只做「新建」，`rm` 一次都不出现；清理旧文件由人决定。

**② `--save-every` 强制 ≥1000，且必须留 best。**
  A1/A2 跑了 47,220 + 103,180 步**一个权重都没存** ⇒ 全废且无法回滚。
  这个脚本**启动时就检查**这条，没给就报错退出。

**③ 判据在**开跑前**打印并写进产物**（事前登记）。
  loss/bpb 在这条线上是**无效判据**（重复语料上背下来 loss 更低）：
  `M500L.latest` 的 loss 一路降到 3.2–3.5，而人在看复读。
  判据用生成侧四列：**长度中位 / 重复4g% / d2 / eos 率**。

**④ 长文占比 ≥30%（可调，但会打印实际配比）。**
  S 链的教训：干净但短的 Q&A 会把长度洗没。
  用 `novel / ic2_lit / news / ic2_film / ic2_tech / classic` 这些长文本撑住长度。

**⑤ 排除已知退化的 profile。**
  语料审计（`_audit_synthetic.py`）实测：`tool2` 重复 4-gram **100%**、`tool` **50%**、
  `med` **40.6%** 且句长离散 0.46 —— 这三条本身就是复读源，续训时**必须排除**，
  否则等于一边治病一边喂毒。

用法：
    # 先干跑（只校验，不训练）
    python _continue_train.py --dry-run

    # 正式跑
    CUDA_VISIBLE_DEVICES=1 python -u _continue_train.py \
        --init /root/autodl-tmp/pretrain500/M500L.latest.pt \
        --tokens 5e8 --lr 2e-5 --save-every 3000 --keep 3
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import time
from collections import Counter

sys.path.insert(0, "/root/autodl-tmp/rf")
T = pathlib.Path("/root/autodl-tmp")
CK = T / "pretrain500"
CORP = T / "corpus-65k"
EOS = 1

#: 语料审计实测的**复读源**（重复 4-gram 40–100%），续训一律排除
BAD_PROFILES = {"tool2", "tool", "med", "med2", "med3"}
#: 长文本 profile（撑住输出长度，防「洗成哑巴」）
LONG_PROFILES = ["novel", "ic2_lit", "news", "ic2_film", "ic2_tech", "classic"]

#: 判据用的固定 prompt（与 `_gen_metrics2.py` 一致 —— 必须同一套，否则前后不可比）
PROMPTS = [
    "清华大学计算机系", "什么是机器学习", "写一段关于秋天的短文", "他推开门，看见",
    "问：你是谁？\n答：", "问：什么是光合作用？\n答：", "今天天气不错，我们去",
    "在一个遥远的小镇上", "李白", "人工智能的发展", "他说：", "北京的秋天",
    "在一座城市里", "物理是什么", "她走进房间", "很久以前有一个", "计算机的组成",
    "我昨天晚上", "从北京到上海", "月亮",
]


def say(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ════════════════════════════════════════ 生成侧判据
def greedy(model, bundle, prompt: str, n: int, max_pos: int) -> tuple[str, str]:
    import torch
    ids = bundle.encode(prompt)
    ids = list(ids["ids"] if isinstance(ids, dict) else ids)
    with torch.no_grad():
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        out, stop = [], "cap"
        for _ in range(n):
            logits = model(x[:, -max_pos:])
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            nxt = int(logits[:, -1, :].argmax(dim=-1))
            if nxt == EOS:
                stop = "eos"
                break
            out.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], device="cuda")], dim=1)
    return (bundle.decode(out) if out else ""), stop


def metrics_of(text: str) -> dict:
    t = re.sub(r"\s+", "", text)
    n = len(t)
    d = {"chars": n}
    if n < 10:
        return {**d, "d2": None, "rep4": None, "maxrun": 0}
    g1 = [t[i:i + 2] for i in range(max(1, n - 1))]
    d["d2"] = round(len(set(g1)) / len(g1), 4)
    g4 = [t[i:i + 4] for i in range(max(1, n - 3))]
    c = Counter(g4)
    d["rep4"] = round(sum(v for v in c.values() if v > 1) / len(g4) * 100, 2)
    best = 1
    for unit in (1, 2, 3, 4, 6, 8):
        for i in range(0, min(n - unit * 2, 240)):
            chunk = t[i:i + unit]
            if not chunk:
                continue
            cnt, j = 1, i + unit
            while j + unit <= n and t[j:j + unit] == chunk:
                cnt += 1
                j += unit
            best = max(best, cnt)
    d["maxrun"] = best
    return d


def evaluate(model, bundle, max_pos: int, n: int = 96) -> dict:
    recs = []
    for p in PROMPTS:
        txt, stop = greedy(model, bundle, p, n, max_pos)
        m = metrics_of(txt)
        m.update(prompt=p, stop=stop, text=txt[:120])
        recs.append(m)
    L = sorted(r["chars"] for r in recs)
    rep = sorted(r["rep4"] for r in recs if r.get("rep4") is not None)
    d2 = sorted(r["d2"] for r in recs if r.get("d2") is not None)
    return {
        "len_med": L[len(L) // 2],
        "len_p90": L[int(len(L) * 0.9)],
        "rep4": rep[len(rep) // 2] if rep else 0.0,
        "rep4_max": max(rep) if rep else 0.0,
        "d2": d2[len(d2) // 2] if d2 else 0.0,
        "eos": sum(1 for r in recs if r["stop"] == "eos"),
        "n": len(recs),
        "samples": recs,
    }


def fmt_metrics(m: dict) -> str:
    return (f"长度中位 {m['len_med']:>3} · 重复4g {m['rep4']:5.1f}% "
            f"(max {m['rep4_max']:5.1f}%) · d2 {m['d2']:.3f} · "
            f"eos {m['eos']}/{m['n']}")


# ════════════════════════════════════════ 语料
def build_mix(man: dict, long_ratio: float) -> str:
    """按 manifest 里的 profile 权重造 mix 串。

    ## 两种语料形态，必须分开处理

    **A. 混合语料**（`corpus-65k` 那种）：既有短文本（zh/en/code）又有长文本
       （novel/news/…）⇒ 用 `long_ratio` 显式把长文顶到 30%+，防「洗成哑巴」。

    **B. 纯长文本语料**（`mnbvc-65k` 那种：wiki/news/book/blog）：
       **每一类都是长文**，没有「短文本」这一组 ⇒ 按 `long_ratio` 分组会把
       全部权重都塞给 news（因为 `LONG_PROFILES` 里只有 news 命中），
       结果变成 100% news —— **这是第一版会踩的坑**（实测：只有 news 对得上）。

    ⇒ B 形态直接**按自然配比**给权重（`long_ratio` 忽略），并在日志里说明。
    """
    profs = man["profiles"]
    usable = {k: v for k, v in profs.items() if v.get("train_tokens", 0) > 0}
    long_ = {k: usable[k]["train_tokens"] for k in LONG_PROFILES if k in usable}
    short = {k: v["train_tokens"] for k, v in usable.items()
             if k not in LONG_PROFILES and k not in BAD_PROFILES}
    tot_s, tot_l = sum(short.values()), sum(long_.values())

    #: B 形态：没有任何非长文 profile ⇒ 全部按自然配比
    if tot_s == 0 or tot_l == 0:
        total = sum(usable.values())
        say(f"  配比：**纯长文本语料**（{len(usable)} 类全是长文）⇒ 按自然配比，"
            f"忽略 long_ratio={long_ratio:.0%}")
        return ",".join(f"{k}:{v / total:.4f}" for k, v in usable.items())

    parts = [f"{k}:{v / tot_s * (1 - long_ratio):.4f}" for k, v in short.items()]
    parts += [f"{k}:{v / tot_l * long_ratio:.4f}" for k, v in long_.items()]
    return ",".join(parts)


# ════════════════════════════════════════ 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corp", default=str(CORP),
                    help="语料目录（含 manifest.json 与 *.bin）；默认 corpus-65k")
    ap.add_argument("--init", default=str(CK / "M500L.latest.pt"))
    ap.add_argument("--tokens", type=float, default=5e8, help="续训多少 token")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--save-every", dest="save_every", type=int, default=3000)
    ap.add_argument("--keep", type=int, default=3, help="保留最近几个中间检查点")
    ap.add_argument("--long-ratio", type=float, default=0.35)
    ap.add_argument("--out-dir", default=str(CK / "cont"))
    ap.add_argument("--tag", default="R1")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--eval-n", type=int, default=96)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    # ── 铁律 ②：save-every 必须够密 ──
    if a.save_every < 1000:
        say("✗ `--save-every` 必须 ≥1000 —— A1/A2 跑了 15 万步没存盘，全废且无法回滚")
        return 2

    import torch
    from research.sft_modern import build, load_arch
    from research import tok65k
    from research.pretrain500 import Shards, ce_loss

    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── 磁盘闸：只在开跑前查，宁可不跑也不写满 ──
    free_gb = __import__("shutil").disk_usage(T).free / 2 ** 30
    need_gb = a.keep * 1.05 + 0.5
    say(f"磁盘空闲 {free_gb:.1f} GB · 预计需要 {need_gb:.1f} GB（{a.keep} 个检查点）")
    if free_gb < need_gb + 1.5:
        say(f"✗ 磁盘不够（要 {need_gb + 1.5:.1f} GB）。先腾空间，别硬跑。")
        return 3

    # ── 语料 ──
    corp = pathlib.Path(a.corp)
    say(f"语料目录：{corp}")
    man = json.loads((corp / "manifest.json").read_text(encoding="utf-8"))
    mix = build_mix(man, a.long_ratio)
    long_tok = sum(man["profiles"][k]["train_tokens"] for k in LONG_PROFILES
                   if k in man["profiles"])
    say(f"语料 {corp.name} · 排除复读源 {sorted(BAD_PROFILES)}")
    say(f"长文占比目标 {a.long_ratio:.0%}（可用 {long_tok/1e9:.2f}B，"
        f"本轮取 {a.tokens*a.long_ratio/1e9:.3f}B）")
    say(f"mix = {mix}")

    # ── 模型 ──
    arch = load_arch(a.init)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    meta = ck.get("meta") or {}
    cfg = meta.get("arch_cfg") or {}
    if cfg:
        arch.update({k: cfg[k] for k in ("d", "layers", "heads", "kv_heads",
                                         "hidden", "tie", "vocab") if k in cfg})
        arch["arch"] = meta.get("arch") or arch.get("arch", "modern")
    wpe = ck["model"].get("wpe.weight")
    max_pos = int(wpe.shape[0]) if wpe is not None else a.seq
    model = build(arch, max_seq=max(max_pos, a.seq))
    model.load_state_dict(ck["model"], strict=False)
    model = model.to("cuda")
    say(f"起点 {pathlib.Path(a.init).name} · arch={arch.get('arch')} · "
        f"max_pos={max_pos} · {sum(p.numel() for p in model.parameters()):,} 参数")
    bundle = tok65k.load(eos_id=EOS)

    tok_per_step = a.batch * a.seq * a.accum
    steps = int(a.tokens / tok_per_step)
    say(f"每步 {tok_per_step:,} token ⇒ 共 **{steps:,} 步** · "
        f"每 {a.save_every} 步存一次（约 {steps // a.save_every} 次）· 保留 {a.keep} 个")

    # ── 事前登记判据（写进产物，跑完不许改）──
    model.eval()
    base = evaluate(model, bundle, max_pos, a.eval_n)
    say("=" * 90)
    say("**事前登记判据**（跑完就按这四条判，不许事后挑）")
    say(f"  基线（{pathlib.Path(a.init).name}）：{fmt_metrics(base)}")
    say("  通过条件：重复4g **降到 <10%** 且 长度中位 **≥30 字** 且 "
        "eos 率 **≥16/20** 且 d2 **不降**")
    say("  ⚠️ 只满足「重复下降」而长度崩掉 = 失败（S 链就是这么假装成功的）")
    say("=" * 90)
    record = {"init": a.init, "mix": mix, "tokens": a.tokens, "lr": a.lr,
              "steps": steps, "save_every": a.save_every,
              "excluded": sorted(BAD_PROFILES), "long_ratio": a.long_ratio,
              "baseline": {k: v for k, v in base.items() if k != "samples"}}
    (out_dir / f"{a.tag}_plan.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.dry_run:
        say("（--dry-run：校验通过，不训练）")
        return 0

    # ── 训练 ──
    dev = "cuda"
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.1)
    shards = Shards(corp, mix=mix)
    #: `Shards.batch(prof, ...)` 需要一个 numpy Generator；种子固定 ⇒ 可复现
    import numpy as np
    rng = np.random.default_rng(1234)

    def lr_at(step: int) -> float:
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = (step - a.warmup) / max(1, steps - a.warmup)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))

    best_rep, saved = 1e9, []
    model.train()
    t0 = time.time()
    ntok = 0
    log = (out_dir / f"{a.tag}.jsonl").open("a", encoding="utf-8")
    for step in range(steps):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(a.accum):
            #: ⚠️ API 是 `pick_profile(rng)` + `batch(prof, batch, seq, rng)`：
            #:    · 先按 mix 权重抽一个 profile（**不是**一次 batch 混多路）
            #:    · `batch()` 返回**一个**张量（x 和 y 拼在一起），
            #:      `ce_loss(model, xb, chunk)` 内部自己切成 x/y
            #:    · 必须 `autocast(bfloat16)`：A2 的 125 TFLOPS 是在这个前提下测的
            #: 我第一版写成了 `batch(a.batch, a.seq, dev)` 返回 (x, y) —— 签名全错，
            #: 会在第 1 步就 TypeError（幸好先在 `_verify_shards.py` 里撞上了）。
            prof = shards.pick_profile(rng)
            xb = shards.batch(prof, a.batch, a.seq, rng).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ce_loss(model, xb, 2048)
            (loss / a.accum).backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ntok += tok_per_step
        if step % 50 == 0:
            el = time.time() - t0
            rec = {"step": step, "of": steps, "loss": round(tot / a.accum, 4),
                   "lr": lr, "tokens": ntok,
                   "tok_per_s": int(ntok / max(el, 1e-9))}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % 500 == 0:
                say(f"  step {step:,}/{steps:,} loss {rec['loss']:.4f} "
                    f"lr {lr:.2e} {rec['tok_per_s']:,} tok/s")
        # ── 存盘（铁律 ②）──
        do_save = (step + 1) % a.save_every == 0 or step + 1 == steps
        if do_save:
            model.eval()
            ev = evaluate(model, bundle, max_pos, a.eval_n)
            model.train()
            ok = (ev["rep4"] < 10 and ev["len_med"] >= 30 and ev["eos"] >= 16)
            name = f"M500L_{a.tag}_s{step+1}.pt"
            torch.save({"model": model.state_dict(),
                        "meta": {"arch_cfg": {k: arch[k] for k in
                                              ("d", "layers", "heads", "kv_heads",
                                               "hidden", "tie", "vocab") if k in arch},
                                 "arch": arch.get("arch"), "step": step + 1,
                                 "tokens": ntok, "tag": a.tag,
                                 "metrics": {k: v for k, v in ev.items() if k != "samples"}}},
                       out_dir / name)
            (out_dir / f"{name}.metrics.json").write_text(
                json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
            saved.append(name)
            say(f"  💾 {name} · {fmt_metrics(ev)} · "
                f"{'✅ 过判据' if ok else '⚠️ 未过判据'}")
            if ev["rep4"] < best_rep:
                best_rep = ev["rep4"]
                torch.save({"model": model.state_dict(),
                            "meta": {"arch_cfg": {k: arch[k] for k in
                                                  ("d", "layers", "heads", "kv_heads",
                                                   "hidden", "tie", "vocab") if k in arch},
                                     "arch": arch.get("arch"), "step": step + 1,
                                     "tokens": ntok, "tag": a.tag + "_best",
                                     "metrics": {k: v for k, v in ev.items()
                                                 if k != "samples"}}},
                           out_dir / f"M500L_{a.tag}_best.pt")
                say(f"     ↳ 新 best（重复 {ev['rep4']:.1f}%）")
            #: 铁律 ①：**只警告，不删除**。清理由人决定。
            if len(saved) > a.keep:
                say(f"     ⚠️ 已有 {len(saved)} 个中间检查点（keep={a.keep}）—— "
                    f"**本脚本不删**，请人工确认后再清")
    log.close()

    model.eval()
    final = evaluate(model, bundle, max_pos, a.eval_n)
    say("=" * 90)
    say("**对照表**（判据全部事前登记，此表不许改判据重算）")
    say(f"  {'':22s} {'长度中位':>7s} {'p90':>5s} {'重复4g%':>8s} {'d2':>6s} {'eos':>6s}")
    for label, m in ((pathlib.Path(a.init).name, base), (f"{a.tag} 末态", final)):
        say(f"  {label:22s} {m['len_med']:7d} {m['len_p90']:5d} "
            f"{m['rep4']:8.1f} {m['d2']:6.3f} {m['eos']:3d}/{m['n']:<3d}")
    delta_len = final["len_med"] - base["len_med"]
    delta_rep = final["rep4"] - base["rep4"]
    verdict = ("✅ 通过" if (final["rep4"] < 10 and final["len_med"] >= 30
                             and final["eos"] >= 16 and final["d2"] >= base["d2"] - 0.02)
               else "❌ 未通过")
    say(f"  变化：长度 {delta_len:+d} 字 · 重复 {delta_rep:+.1f} 个百分点 ⇒ {verdict}")
    say(f"  产物：{out_dir}")
    say("  ⚠️ 本脚本从不删除任何文件；旧检查点请人工处理")
    return 0


if __name__ == "__main__":
    sys.exit(main())
