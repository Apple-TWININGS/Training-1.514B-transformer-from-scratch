"""say.py —— 在**本机 CPU** 上跟自己的 char 模型说一句话（一次性，非交互）。

为什么要有它（而不是直接用 ``research/chat.py``）：那个 REPL 的解码档是
**采样 + 重复惩罚 1.15 + ``rfind`` 截到最后一个句末标点**，而今晚实测出两件事 ——
(1) 采样档未播种时同一题面读数极差可达 0.50，贪心则逐位可复现；
(2) 「遇 EOS 停，没有 EOS 就在**第一个**句末标点停」这条零成本规则把「整段一句话」
从 1/72 抬到 20/72。本脚本 = **贪心 + 那两条停止规则**，于是它可复现、可被界面调用。

复用的是仓库现有代码，不是重写一份：``sample.load_checkpoint`` / ``sample.resolve_tokenizer``
（权重与词表）、``sample.decode_loop``（采样档）、``sft_eos.wrap`` + ``EOS_ID``
（哨兵 ↔ 23316 的映射，也是「23316 不在词表里」这件事的唯一出处）、
``chat.QA_TEMPLATE``（题面模板）、``eos_stop_rules.ENDERS`` + ``apply_rule2``（句末标点规则）。

⚠️ 停止顺序与 ``eos_stop_rules`` 的 R2 臂一致：**EOS 优先**（它在循环里判），句末标点那条
只负责把文本切到第一个 ``。！？…``。**不能**把句末标点塞进循环提前退出 —— 那样会丢掉
「模型这一步本来就选了 EOS」这个事实：实测题面 ``问：什么是光合作用？\\n答：`` 第 9 步
argmax 就是 EOS，早停会把它报成 ``stop_pos=-1``（文本仍是同样的 8 个字）。

⚠️ 只跑 CPU（``device="cpu"`` 写死，不提供 ``--device``）：A800 上有 16.5 小时的
250M 训练在跑，一行 GPU 都不许碰。

接口与 stdout 契约::

    python say.py --prompt "什么是光合作用？" --qa [--model eos|a15|cont] [--n 48] [--temp 0.0] [--json]
    echo <题面> | python say.py --stdin --json --model eos --n 64

* ``--prompt`` 与 ``--stdin`` 二选一；给了 ``--stdin`` 就**忽略** ``--prompt``，
  题面从标准输入读**全文**（末尾换行原样保留 —— 模板自带的 ``\\n`` 是题面的一部分）。
* ``--qa`` 把裸问题套上 ``chat.QA_TEMPLATE``；不套时题面**原样**送进模型。
* 默认 ``--model eos``（``sft-cont-eos.pt``，三个里唯一学过 EOS 的）、``--temp 0.0``（贪心）、``--n 48``。
* **stdout 只有**：非 ``--json`` 时是续写正文（不含题面）；``--json`` 时是**一行** JSON。
  一切状态/耗时/告警都走 stderr，绝不混进 stdout。
* stdout 是 UTF-8 字节（走仓库的 ``console_utf8.enable_utf8_output``）；用 GBK 解码会乱码。
  JSON 用 ``ensure_ascii=False``，与仓库「文本一律 UTF-8」的约定一致（见 tests/test_text_encoding.py）。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO = pathlib.Path(r"D:\my_projects\Training-a-transformer-from-scratch")
EVID = pathlib.Path(r"D:\my_projects\_eos_evidence")
for _p in (str(REPO), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from console_utf8 import enable_utf8_output  # noqa: E402
from eos_stop_rules import ENDERS, apply_rule2  # noqa: E402
from research.chat import QA_TEMPLATE  # noqa: E402
from research.sample import decode_loop, load_checkpoint, resolve_tokenizer  # noqa: E402
from research.sft_eos import EOS_ID, wrap  # noqa: E402

#: ``--model`` 的三个字面量 → 权重。⚠️ 按**实有**路径写：`sft-cont-eos.pt` 在
#: `_eos_evidence/sft-eos/` 子目录下，不在 `_eos_evidence/` 根 —— 照任务书给的路径直接
#: 拼接会 FileNotFoundError。（已核实三个文件都在。）
MODELS = {
    "eos": EVID / "sft-eos" / "sft-cont-eos.pt",
    "a15": EVID / "sft-A15.pt",
    "cont": EVID / "sft-cont.pt",
}

#: ``--n`` 上限。256 够用，再大只是让 CPU 上的一次调用更慢。
MAX_N = 256


def read_prompt(args) -> str:
    """题面：``--stdin`` 读标准输入全文（原样，不 strip），否则用 ``--prompt``。

    ⚠️ 不 strip 的理由：模板 ``问：{q}\\n答：`` 自带换行，调用方从 stdin 送来的末尾
    那个 ``\\n`` 是题面的组成部分；strip 掉等于偷偷改了题面，读数就没法跟别的实验对齐。
    编码按 utf-8-sig → utf-8 → gbk 依次试（中文 Windows 的管道可能是 GBK 字节）。

    ``--qa`` 时把**裸问题**套上 :data:`QA_TEMPLATE`（模板的唯一定义在 ``research/chat.py``）
    —— 这样调用方不必在命令行里塞字面 ``\\n``，而那个 ``\\n`` 正是 Windows 引号规则
    最爱撕碎的东西。
    """
    if args.stdin:
        raw = sys.stdin.buffer.read()
        text = None
        for enc in ("utf-8-sig", "utf-8", "gbk"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        prompt = raw.decode("utf-8", errors="replace") if text is None else text
    else:
        prompt = args.prompt
    return QA_TEMPLATE.format(q=prompt) if args.qa else prompt


def greedy_ids(model, bundle, prompt_ids, n_tokens, eos_id):
    """贪心解码，**只**在 EOS 处停。返回 ``(生成 id, stop_pos)``。

    ⚠️ **必须贪心**：实测采样档未播种时同一题面读数极差可达 0.50，而贪心逐位可复现 ——
    所以这个循环只做 ``argmax``，温度/top-k/top-p 一概不参与。

    ``stop_pos`` 从 1 起算，``-1`` = 写满预算没触发（与 ``sft_eos.stop_position_stats``
    同一口径）。句末标点的截断**不在这里**做 —— 见 :func:`generate` 顶部的说明。
    """
    x = torch.tensor([prompt_ids], dtype=torch.long, device="cpu")
    past = None
    out: list[int] = []
    with torch.no_grad():
        for step in range(n_tokens):
            cur = x[:, -1:] if past is not None else x
            logits, past = model(cur, past)
            nxt = logits[:, -1, :].float().argmax(dim=-1, keepdim=True)
            tok = int(nxt.item())
            if tok == eos_id:
                return out, step + 1
            out.append(tok)
            x = torch.cat([x, nxt], dim=1)
            if x.size(1) > model.config.block_size:
                x = x[:, -model.config.block_size:]
                past = None
    return out, -1


def generate(model, bundle, prompt_ids, n_tokens, temp, seed) -> dict:
    """解码 + 停止规则。返回 ``text / steps / stop_pos / kept / why / pad_hits``。

    ``steps`` 是**实际走了几步**（EOS 那一步也算 —— 它与 ``stop_pos`` 因此可对齐）；
    ``kept`` 是 ``text`` 真正由多少个 token 组成（句末标点截断后会更小）。
    两个数都给，是因为「写满 48 步」与「留下 12 个字」是两件事，混成一个数就会
    把「模型不想停」读成「模型说了 48 个字」。

    ``why``：``eos``（EOS 先停）/ ``enders``（文本被切到第一个句末标点）/ ``budget``（写满）。
    ``pad_hits``：生成了多少个 **≥ 词表大小(23316)** 的 id —— 它们在 ``char`` 表里解成空串，
    于是「悄悄少字」。它必须报出来，否则这种情况在输出里完全看不见。
    """
    if temp <= 0.0:
        ids, stop_pos = greedy_ids(model, bundle, prompt_ids, n_tokens, EOS_ID)
        steps = len(ids) + (1 if stop_pos > 0 else 0)
    else:
        torch.manual_seed(seed)
        ids = decode_loop(model, prompt_ids, n_tokens, temperature=float(temp), top_k=200,
                          top_p=0.95, repeat_penalty=1.0, greedy=False, device="cpu")
        steps, stop_pos = len(ids), -1
        if EOS_ID in ids:
            stop_pos = ids.index(EOS_ID) + 1
            ids = ids[:stop_pos - 1]
    pad_hits = sum(1 for t in ids if t >= bundle.vocab_size)
    raw = bundle.decode(ids)
    text, cut = apply_rule2(raw)
    kept = list(bundle.encode(text)) if cut else ids
    why = "eos" if stop_pos > 0 else ("enders" if cut else "budget")
    return {"text": text, "steps": steps, "stop_pos": stop_pos, "kept": len(kept),
            "why": why, "pad_hits": pad_hits, "raw_chars": len(raw)}


def main() -> int:
    t0 = time.time()
    enable_utf8_output()
    p = argparse.ArgumentParser(description="在本机 CPU 上跟 char 模型说一句话（贪心）")
    p.add_argument("--prompt", default="", help="题面；含换行时请用 --stdin")
    p.add_argument("--stdin", action="store_true", help="题面从标准输入读全文（忽略 --prompt）")
    p.add_argument("--qa", action="store_true",
                   help=f"把题面套上 chat.QA_TEMPLATE（{QA_TEMPLATE!r}），省得在命令行塞 \\n")
    p.add_argument("--model", choices=sorted(MODELS), default="eos",
                   help="eos=sft-cont-eos.pt（首选）/ a15=sft-A15.pt / cont=sft-cont.pt")
    p.add_argument("--n", type=int, default=48, help=f"最多生成多少 token（≤{MAX_N}）")
    p.add_argument("--temp", type=float, default=0.0, help="0.0=贪心（默认、可复现）")
    p.add_argument("--seed", type=int, default=0, help="仅 --temp>0 时用于播种")
    p.add_argument("--json", action="store_true", help="stdout 打一行 JSON")
    args = p.parse_args()

    if not 1 <= args.n <= MAX_N:
        raise SystemExit(f"--n 必须在 1..{MAX_N} 之间，收到 {args.n}")
    ckpt = MODELS[args.model]
    if not ckpt.is_file():
        raise SystemExit(f"权重不存在：{ckpt}")

    prompt = read_prompt(args)
    t_read = time.time()
    model, meta = load_checkpoint(ckpt, "cpu")
    bundle = wrap(resolve_tokenizer(meta))
    t_load = time.time()

    ids = bundle.encode(prompt)
    # ⚠️ 上下文只有 block_size(1024)：从**左边**丢最早的历史，保证「答：」和最近的题
    # 一定在窗口里（丢右边等于把题目本身切了）。48 个 token 的预算下这里几乎不触发。
    budget = max(16, model.config.block_size - args.n - 1)
    if len(ids) > budget:
        ids = ids[-budget:]
    t_pre = time.time()
    r = generate(model, bundle, ids, args.n, args.temp, args.seed)
    t_gen = time.time()

    post = (meta.get("posttrain") or {}).get("stage")
    print(f"[stderr] {ckpt.name} 变体={meta.get('variant')} 分词器={bundle.family}"
          f" 后训练={post or '（无）'} 模式={'贪心' if args.temp <= 0 else f'采样 temp={args.temp}'}"
          f" 停止={r['why']} stop_pos={r['stop_pos']} 步数={r['steps']}"
          f" 留下 {r['kept']} token / {len(r['text'])} 字"
          f"（原文 {r['raw_chars']} 字）pad_id={r['pad_hits']}", file=sys.stderr)
    print(f"[stderr] 读题面 {t_read - t0:.1f}s / 载权重 {t_load - t_read:.1f}s"
          f" / 解码 {t_gen - t_pre:.1f}s / 进程总计 {time.time() - t0:.1f}s"
          f" ({r['steps'] / max(1e-6, t_gen - t_pre):.2f} token/s)", file=sys.stderr)

    if args.json:
        print(json.dumps({"text": r["text"], "prompt": prompt, "n_tokens": r["steps"],
                          "stop_pos": r["stop_pos"], "model": args.model,
                          "n_tokens_kept": r["kept"], "stop_why": r["why"]},
                         ensure_ascii=False))
    else:
        print(r["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
