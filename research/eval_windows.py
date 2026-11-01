"""验证集窗口抽样方差：论文里**唯一一个承认没量过**的误差项。

问题是什么
----------
§6.1 比较两种测量时，探针的 SE 含「训练种子 + 窗口网格」两项，而 BPB 只有种子项。
区别来自评测方式：BPB 在**固定的 64 个验证窗口**上算（`runner.fixed_windows`），
窗口一旦固定就不再变动 —— 于是跨 seed 的方差里没有窗口这一项。

「固定」不等于「没有抽样方差」。换一组窗口，BPB 会变，而这个变动量在这个项目里
从来没被量过。它也不完全抵消：64 × 1024 个 token 在 `byte` 上覆盖 64 KB 文本，
在 `char` 上覆盖约 185 KB —— 不同分词器的窗口**不落在同一段文本上**。

所以论文里每个 loss 的 t 都是它自身锐利度的**上界**（这一点写在 §6.1）。

这个模块做什么
--------------
同一个 checkpoint，用 K 组不同的窗口各算一次 BPB，直接量出跨窗口的标准差 σ_w。
窗口用**文本位置分数**指定（而不是 token 下标），这样不同分词器的第 k 组窗口
落在**同一段文本**上 —— 于是两个变体在第 k 组窗口上的差是配对差，
其跨组标准差就是「跨变体相减时**没有抵消掉**的那部分窗口方差」。

这比「假设它与探针窗口同量级」强得多：那是个论证，这是个数。

用法::

    python -m research.eval_windows \
        --results research/results/pilot-l.jsonl \
        --corpus corpus/wiki-330m \
        --sets 8 --windows 64 --device cuda:3 \
        --out research/results/pilot-l-evalwindows.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import statistics as st
import sys

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from console_utf8 import enable_utf8_output  # noqa: E402
from data.pipeline import TokenizedCorpus  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402
from research.bpb import bits_per_byte  # noqa: E402
from research.jsonl import read_jsonl  # noqa: E402
from research.qualitative import resolve_checkpoint, resolve_tokenizer_spec  # noqa: E402


def window_fractions(n_sets: int, n_windows: int, seed: int = 0) -> list[list[float]]:
    """K 组窗口起点，表示为**流长度的分数**。

    第 0 组是确定性均匀网格（与训练时同一套「均匀铺开」的精神），
    其余组在半个格距内抖动。用分数而不是 token 下标，是为了让**不同分词器**
    的第 k 组窗口覆盖同一段文本 —— 配对差才有意义（见模块 docstring）。

    抖动幅度取半个格距：再大就会让相邻窗口重叠或换序，窗口集就不再是
    「同一批窗口的另一种抽样」，而变成「另一批完全不同的窗口」。
    """
    if n_windows < 1:
        raise ValueError("n_windows 必须 ≥ 1")
    base = [(i + 0.5) / n_windows for i in range(n_windows)]
    rng = random.Random(seed)
    span = 0.5 / n_windows
    out = [list(base)]
    for _ in range(max(0, n_sets - 1)):
        out.append([min(1.0 - 1e-6, max(1e-6, f + rng.uniform(-span, span)))
                    for f in base])
    return out


def starts_from_fractions(length: int, seq_len: int, fractions: list[float]) -> list[int]:
    """分数 → 窗口起点下标。"""
    span = length - seq_len - 1
    if span < 1:
        raise ValueError(f"验证集太短：length={length}, seq_len={seq_len}")
    return sorted({max(0, min(span, int(round(f * span)))) for f in fractions})


@torch.no_grad()
def evaluate_starts(model, tokens: torch.Tensor, starts: list[int], seq_len: int,
                    byte_table: torch.Tensor, dev, use_amp: bool = True):
    """与 ``runner.evaluate`` 同一套口径：NLL 求和、字节数按 token 的字节数累加。

    口径必须一致 —— 换个写法算出的 BPB 与结果文件里的值不可比，
    而这个模块的全部意义就是与那些值比较。
    """
    model.eval()
    nll = 0.0
    n_byte = 0
    for s in starts:
        xb = tokens[s:s + seq_len].unsqueeze(0).to(dev).long()
        yb = tokens[s + 1:s + seq_len + 1].unsqueeze(0).to(dev).long()
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=use_amp and dev.type == "cuda"):
            logits, _ = model(xb)
        nll += float(F.cross_entropy(logits[0].float(), yb[0], reduction="sum"))
        n_byte += int(byte_table[yb[0].cpu()].sum())
    return nll, n_byte


def evaluate_variant(corpus: pathlib.Path, checkpoint: pathlib.Path, tokenizer_name: str,
                     fractions: list[list[float]], windows: int, seq_len: int,
                     dev) -> dict:
    """一个变体在 K 组窗口下的 BPB。"""
    tc = TokenizedCorpus(corpus, tokenizer_name)
    tokens = tc.load_dtype("val")
    byte_table = tc.byte_lengths()

    raw = torch.load(checkpoint, map_location=dev)
    model = GPT(GPTConfig(**raw["config"]))
    model.load_state_dict(raw["model"])
    model.to(dev).eval()

    bpbs = []
    for fr in fractions:
        starts = starts_from_fractions(len(tokens), seq_len, fr)
        nll, n_byte = evaluate_starts(model, tokens, starts, seq_len, byte_table, dev)
        bpbs.append(bits_per_byte(nll, n_byte))
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "variant": raw["meta"].get("variant"),
        "checkpoint": str(checkpoint),
        "n_tokens_val": int(len(tokens)),
        "bpb_per_set": bpbs,
        "mean": st.fmean(bpbs),
        "sd_across_sets": st.stdev(bpbs) if len(bpbs) > 1 else float("nan"),
    }


def paired_report(per_variant: dict[str, dict]) -> dict:
    """两两配对的窗口项：跨变体相减时**没有抵消掉**的那部分方差。"""
    out = {}
    names = sorted(per_variant)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            da = per_variant[a]["bpb_per_set"]
            db = per_variant[b]["bpb_per_set"]
            if len(da) != len(db):
                continue
            diff = [x - y for x, y in zip(da, db)]
            out[f"{a}|{b}"] = {
                "delta_mean": st.fmean(diff),
                "sd_paired": st.stdev(diff) if len(diff) > 1 else float("nan"),
                "sem_paired": (st.stdev(diff) / len(diff) ** 0.5) if len(diff) > 1
                else float("nan"),
                "min": min(diff),
                "max": max(diff),
                "sign_stable": all(d > 0 for d in diff) or all(d < 0 for d in diff),
            }
    return out


def corrected_pair_tests(rows: list[dict], paired: dict) -> dict:
    """把窗口项加进两两比较：论文里每个 loss 的 t 因此要**下调**。

    构造（每一步都写清楚，因为它会被写进论文）：

      1. Δ = 变体 A 的均值 − 变体 B 的均值（各自的 seed 均值，来自结果文件）；
      2. SE_seed = sqrt(SD_A²/n_A + SD_B²/n_B) —— 就是论文现在用的那一个；
      3. 窗口项：同一次实验里，**所有 run 共用同一组窗口**，所以窗口偏移在
         单个变体内部是共模的、进不了跨 seed 的方差；但 A 与 B 的窗口不落在
         同一段文本上（64×1024 token 在 byte 上是 64 KB，在 char 上是 185 KB），
         所以它**不能完全抵消**。`paired` 里量到的 σ_pair 正是「配对后剩下的那部分」；
      4. SE_total = sqrt(SE_seed² + σ_pair²)。

    ⚠️ 第 3 步里 σ_pair 是**下界**：本模块的窗口按文本位置分数对齐，比训练时
       `fixed_windows` 在两套 token 流上的实际对齐程度更好，所以真实的不抵消量
       不会比它更小。用它算出的 t 因此仍然偏乐观 —— 但比「完全不估」诚实得多。
    """
    from research.pilot_analysis import welch  # 延迟导入，避免循环

    by_variant: dict[str, list[float]] = {}
    for r in rows:
        v = str(r.get("variant"))
        if r.get("val_bpb") is not None:
            by_variant.setdefault(v, []).append(float(r["val_bpb"]))

    out = {}
    for key, p in paired.items():
        a, b = key.split("|")
        va, vb = by_variant.get(a, []), by_variant.get(b, [])
        if len(va) < 2 or len(vb) < 2:
            out[key] = {"available": False,
                        "reason": f"seed 不足（{a}:{len(va)} {b}:{len(vb)}），"
                                  f"无法算种子项"}
            continue
        sd_a, sd_b = st.stdev(va), st.stdev(vb)
        se_seed = (sd_a ** 2 / len(va) + sd_b ** 2 / len(vb)) ** 0.5
        delta = st.fmean(va) - st.fmean(vb)
        sig = p["sd_paired"] if p["sd_paired"] == p["sd_paired"] else 0.0
        se_total = (se_seed ** 2 + sig ** 2) ** 0.5
        out[key] = {
            "available": True,
            "delta": delta,
            "n_a": len(va), "n_b": len(vb),
            "se_seed": se_seed,
            "sd_window_paired": sig,
            "se_total": se_total,
            "t_seed_only": delta / se_seed if se_seed > 0 else float("nan"),
            "t_with_window": delta / se_total if se_total > 0 else float("nan"),
            "inflation": (se_total / se_seed) if se_seed > 0 else float("nan"),
        }
    return out


def tokenizer_dir_name(meta: dict, corpus: pathlib.Path | None = None) -> str:
    """从 checkpoint 的 meta 解出**落盘产物的目录名**（如 ``char-pad32000``）。

    ⚠️ 这里修过一个运算符优先级陷阱。原来的写法是::

        name = str(meta.get("tokenizer_name") or f"{spec}-pad{pad}" if pad else spec)

    条件表达式比 ``or`` 绑定得更松，所以它其实解析成::

        name = (meta["tokenizer_name"] or f"{spec}-pad{pad}") if pad else spec

    也就是 **pad 为空时直接丢掉 tokenizer_name**。对我们的实验恰好没事（都带
    pad），但这属于「恰好对了」—— 一旦某个臂不补词表，它就会去读一个不存在的
    目录名，而错误会出现在加载分词器的地方，与优先级毫无关系。

    ⚠️ 第二个坑（2026-10-04 实测）：**meta 里的名字未必等于磁盘上的目录名**。
    ``bpe-32000`` 的自然词表恰好等于补齐目标 32000，于是 ``pad_vocab`` 当时提前
    返回、名字没加后缀，而目录是由**探针**命名的（探针词表只有几百，恒加后缀）。
    结果目录叫 ``bpe-32000-pad32000``、meta 里叫 ``bpe-32000``，按 meta 找目录 →
    KeyError / 安静地「六个变体全部缺失」。根因已在 ``pad_vocab`` 修掉（现在无条件
    对齐到探针口径），但**磁盘上已经存在的产物不会自己改名**，所以这里按
    ``corpus`` 实有的目录做一次校正。
    """
    spec, pad = resolve_tokenizer_spec(meta)
    name = str(meta.get("tokenizer_name") or "")
    if name:
        got = name
    else:
        got = f"{spec}-pad{pad}" if pad else spec
    if corpus is not None:
        root = pathlib.Path(corpus)
        dirs = [d.name for d in root.glob("tokenized-*/[!.]*") if d.is_dir()]
        if dirs and got not in dirs:
            alt = f"{got}-pad{pad}" if pad else None
            if alt and alt in dirs:
                return alt
    return got


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="验证集窗口抽样方差")
    p.add_argument("--results", required=True, help="含 checkpoint 字段的结果 JSONL")
    p.add_argument("--corpus", required=True, help="目录语料（要有 tokenized 产物）")
    p.add_argument("--sets", type=int, default=8, help="抽几组窗口")
    p.add_argument("--windows", type=int, default=64, help="每组几个窗口")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rows, report = read_jsonl(pathlib.Path(args.results),
                              require=("variant", "val_bpb"))
    if report.bad:
        print(f"[warn] {len(report.bad)} 行解析失败", file=sys.stderr)
    ckpts = {}
    for r in rows:
        if r.get("checkpoint"):
            v = str(r["variant"])
            if v not in ckpts or float(r["val_bpb"]) < float(ckpts[v]["val_bpb"]):
                ckpts[v] = r
    if not ckpts:
        print("结果里没有 checkpoint —— 无法量窗口方差")
        return 1

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    fractions = window_fractions(args.sets, args.windows, args.seed)
    corpus = pathlib.Path(args.corpus)
    print(f"设备 {dev}；{args.sets} 组 × {args.windows} 个窗口 × seq_len {args.seq_len}")

    per_variant = {}
    for v in sorted(ckpts):
        # ⚠️ 结果行里记的是**训练时那台机器**的绝对路径。同一台机器上分析时原样命中；
        #    云上训练、本地分析时（常态）必须靠 resolve_checkpoint 按文件名找回来 ——
        #    否则六个变体会全部安静地「缺失」，而这个函数照样 rc=0。
        ck = resolve_checkpoint(ckpts[v]["checkpoint"])
        if ck is None:
            print(f"  {v}: checkpoint 缺失，跳过（记录的是 {ckpts[v]['checkpoint']}）")
            continue
        meta = torch.load(ck, map_location="cpu")["meta"]
        name = tokenizer_dir_name(meta, corpus)
        res = evaluate_variant(corpus, ck, name, fractions, args.windows,
                               args.seq_len, dev)
        per_variant[v] = res
        print(f"  {v:12s} 结果文件 val_bpb={float(ckpts[v]['val_bpb']):.4f}  "
              f"本次 {args.sets} 组均值={res['mean']:.4f}  "
              f"跨组 SD={res['sd_across_sets']:.4f}")

    paired = paired_report(per_variant)
    corrected = corrected_pair_tests(rows, paired)
    payload = {
        "corpus": str(corpus),
        "sets": args.sets,
        "windows": args.windows,
        "seq_len": args.seq_len,
        "seed": args.seed,
        "reported": {v: float(ckpts[v]["val_bpb"]) for v in per_variant},
        "per_variant": per_variant,
        "paired": paired,
        "corrected_pair_tests": corrected,
    }
    if per_variant:
        sds = [d["sd_across_sets"] for d in per_variant.values()]
        print(f"\n跨窗口 SD：{min(sds):.4f} – {max(sds):.4f} BPB"
              f"（这是单个 BPB 读数里**没有**进误差棒的那一项）")
    for key, c in corrected.items():
        if not c.get("available"):
            print(f"  {key}: {c['reason']}")
            continue
        print(f"  {key}: Δ={c['delta']:+.4f}  SE_seed={c['se_seed']:.4f}  "
              f"σ_window={c['sd_window_paired']:.4f}  "
              f"t={c['t_seed_only']:.2f} → **{c['t_with_window']:.2f}**"
              f"（误差棒放大 {c['inflation']:.2f}×）")
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
