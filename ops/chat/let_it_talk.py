"""让 L 档的 checkpoint 开口说话（现在能开口的只有 byte 臂）。

为什么只有 byte 臂能立刻开口：
    生成需要**与训练时逐位相同的分词器**。char / bpe / subchar / entropybpe 的词表
    或 merge 都是从 wiki-330m 语料上学的，而那些产物在租用的机器上（已关机）——
    本地只有权重。**byte 不需要语料**：它的词表是固定的 256 个字节（GPT-2 的
    bytes→unicode 映射，按字节序），随时可重建。所以它是唯一能离线开口的。

顺带：byte 臂的每个 token 就是一个字节，所以「生成了多少 token」= 「写了多少字节」，
    中文字符 3 字节。§5.5 量的那个「等 token 预算下 byte 写不完一个字符」在这里会
    直接看见（结尾出现截断字符 → U+FFFD）。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
sys.path.insert(0, str(REPO))

from data.tokenizers import build  # noqa: E402
from models.gpt import GPT, GPTConfig  # noqa: E402

CKPT = REPO / "checkpoints" / "runs"


def load_byte_model(name: str, device: str = "cpu"):
    raw = torch.load(CKPT / name, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**raw["config"])
    model = GPT(cfg)
    missing = model.load_state_dict(raw["model"], strict=True)
    model.eval().to(device)
    bundle = build("byte")          # 固定词表，不需要语料
    return model, bundle, raw.get("meta", {}), missing


def talk(model, bundle, prompt: str, n: int, temperature: float, top_k, greedy: bool,
         device: str = "cpu") -> str:
    ids = [b + 1 for b in prompt.encode("utf-8")]      # 本项目 byte 词表的约定
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=n, temperature=temperature,
                             top_k=top_k, sample=not greedy)
    gen = out[0].tolist()
    raw = bytes(t - 1 for t in gen)
    text = raw.decode("utf-8", errors="replace")
    tail = "" if text and text[-1] != "\ufffd" else "   ← 结尾是截断的字符（§5.5 那条）"
    return text + tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="1bd80d0fcddfc8ba.pt", help="默认 byte seed0")
    ap.add_argument("--prompt", default="清华大学计算机系")
    ap.add_argument("--n", type=int, default=400, help="生成多少 token（byte 臂 = 字节）")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=200)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    model, bundle, meta, _ = load_byte_model(args.ckpt)
    cfg = model.config
    print(f"checkpoint {args.ckpt}")
    print(f"  变体={meta.get('variant')} seed={meta.get('seed')} "
          f"分词器={meta.get('tokenizer_name')} vocab_pad={meta.get('vocab_pad')}")
    print(f"  模型 {cfg.n_layer} 层 / d={cfg.n_embd} / heads={cfg.n_head} / "
          f"ctx={cfg.block_size} / 词表(模型侧)={cfg.vocab_size}")
    print(f"  参数量 {model.num_params():,}；分词器 byte（{bundle.vocab_size} 个 token，"
          f"1 token = 1 字节）")
    print(f"  提示词 {args.prompt!r}（{len(args.prompt.encode('utf-8'))} 字节）\n")
    for i in range(args.runs):
        text = talk(model, bundle, args.prompt, args.n, args.temperature, args.top_k,
                    args.greedy)
        head = args.prompt + text
        print(f"--- 第 {i + 1} 段（{args.n} 字节 ≈ {args.n / 3:.0f} 汉字）---")
        print(head)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
