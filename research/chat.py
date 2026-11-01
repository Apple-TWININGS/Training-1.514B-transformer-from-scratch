"""跟模型对话：交互式 REPL + 一次性问答。

**先说清它现在是什么。** 基座是在中文维基上做**下一 token 预测**训出来的，没见过
问答格式 —— 所以「跟他对话」在 SFT 之前**本质上还是续写**：你问「中国的首都是哪里」，
它会接着写一篇以这句话开头的维基条目。本工具把这件事做得体面（套上 ``问：/答：``
模板、加重复惩罚、按句截断），但**它不会因此获得知识**。

要真正的问答壳，只有一条路：先跑 ``research.posttrain sft``（SFT 数据里含
``build_qa_pairs`` 机械挖出来的真问答对），然后拿 SFT 后的 checkpoint 进本工具。

三个使用上的硬约束（都会在界面上说出来，不藏着）：

* **上下文只有 1024 token。** 多轮对话几乎立刻超预算 —— 本工具从**左边**丢最早的历史，
  并明确打印丢了多少字。1024 换成一个中文的问答轮次大约只够 2–3 轮。
* **没有 EOS。** 它不会自己停，所以每次回答都是「写满 N 个 token 后被切断」。
  ``--stop-at-sentence`` 会把尾巴切到最后一个句末标点，让读起来像说完了。
* **贪心会复读。** 默认用重复惩罚 1.15；``/greedy`` 可以直接看到那个退化。

命令（交互模式）：``/reset`` 清空历史、``/temp 0.8``、``/greedy``、``/n 120``、
``/template qa|continue``、``/quit``。
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from console_utf8 import enable_utf8_output  # noqa: E402
from research.qualitative import resolve_checkpoint  # noqa: E402
from research.sample import decode_loop, load_checkpoint, resolve_tokenizer  # noqa: E402

#: 问答模板。必须与 SFT 数据里用的一致 —— 不一致的话 SFT 学到的壳对不上，
#: 模型会把它当成一段没见过的文本继续写（而症状看起来像「SFT 没效果」）。
QA_TEMPLATE = "问：{q}\n答："

#: 纯续写模板（什么都不加）。
CONTINUE_TEMPLATE = "{q}"


def build_prompt(history: list[tuple[str, str]], question: str, template: str) -> str:
    """历史 + 本轮问题 → 送进模型的文本（含模板）。"""
    parts = []
    for q, a in history:
        parts.append(QA_TEMPLATE.format(q=q) + a if template == "qa" else f"{q}{a}")
    tail = (QA_TEMPLATE.format(q=question) if template == "qa" else question)
    return "".join(parts) + tail


def trim_to_context(ids: list[int], budget: int) -> tuple[list[int], int]:
    """把超预算的 prompt **从左边**截断，并报告丢了多个 token。

    为什么从左边：右端是「答：」标记与最近的一问，丢掉它等于把题目本身切了；
    丢掉的是最早的历史 —— 那是最不重要的部分。返回值里的丢弃量是给界面显示用的：
    静默截断会让人以为「模型记不住前面说的话」，而其实是工具把历史扔了。
    """
    if len(ids) <= budget:
        return ids, 0
    return ids[-budget:], len(ids) - budget


class Chat:
    def __init__(self, model, bundle, *, template: str = "qa", n: int = 96,
                 temperature: float = 0.8, top_k: int = 200, top_p: float = 0.95,
                 repeat_penalty: float = 1.15, greedy: bool = False,
                 stop_at_sentence: bool = True, device: str = "cpu"):
        self.model, self.bundle = model, bundle
        self.template, self.n = template, n
        self.temperature, self.top_k, self.top_p = temperature, top_k, top_p
        self.repeat_penalty, self.greedy = repeat_penalty, greedy
        self.stop_at_sentence, self.device = stop_at_sentence, device
        self.history: list[tuple[str, str]] = []

    # ------------------------------------------------------------------ 一轮
    def ask(self, question: str) -> dict:
        prompt = build_prompt(self.history, question, self.template)
        ids = self.bundle.encode(prompt)
        budget = max(16, self.model.config.block_size - self.n - 1)
        ids, dropped = trim_to_context(ids, budget)
        gen = decode_loop(self.model, ids, self.n, temperature=self.temperature,
                          top_k=self.top_k, top_p=self.top_p,
                          repeat_penalty=self.repeat_penalty, greedy=self.greedy,
                          device=self.device)
        text = self._decode(gen)
        if self.stop_at_sentence:
            cut = max((text.rfind(ch) for ch in "。！？…"), default=-1)
            if cut >= 0:
                text = text[:cut + 1]
        self.history.append((question, text))
        return {"question": question, "answer": text, "n_tokens": len(gen),
                "dropped_tokens": dropped, "prompt_chars": len(prompt)}

    def _decode(self, ids: list[int]) -> str:
        if getattr(self.bundle, "family", "") == "byte":
            return bytes((t - 1) for t in ids).decode("utf-8", errors="replace")
        return self.bundle.decode(ids)

    def reset(self) -> None:
        self.history.clear()


def main() -> int:
    enable_utf8_output()
    p = argparse.ArgumentParser(description="跟模型对话（续写 / 问答两种模板）")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--ask", default=None, help="一次性提问后退出（不给就进交互模式）")
    p.add_argument("--template", choices=["qa", "continue"], default="qa")
    p.add_argument("--n", type=int, default=96, help="每轮最多生成多少 token")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repeat-penalty", type=float, default=1.15)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    ck = resolve_checkpoint(args.checkpoint)
    if ck is None:
        raise SystemExit(f"找不到 checkpoint：{args.checkpoint}")
    model, meta = load_checkpoint(ck, args.device)
    bundle = resolve_tokenizer(meta)
    chat = Chat(model, bundle, template=args.template, n=args.n,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                repeat_penalty=args.repeat_penalty, greedy=args.greedy,
                device=args.device)

    post = (meta.get("posttrain") or {}).get("stage")
    print(f"{ck.name}  变体={meta.get('variant')}  分词器={bundle.family}"
          f"  后训练={post or '（无，纯基座）'}")
    print(f"上下文 {model.config.block_size} token；每轮最多生成 {args.n}；模板 {args.template}")
    if not post:
        print("⚠️ 这是**纯基座**：它没见过问答格式，只会顺着你的话继续写维基条目。")
        print("   要真的问答壳，先跑 research.posttrain sft（数据里含 build_qa_pairs 的问答对）。")

    if args.ask:
        r = chat.ask(args.ask)
        if r["dropped_tokens"]:
            print(f"（历史被截断，丢了 {r['dropped_tokens']} 个 token）")
        print(f"\n{r['answer']}")
        return 0

    print("输入问题；/reset /temp X /greedy /n X /template qa|continue /quit")
    while True:
        try:
            line = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            return 0
        if line == "/reset":
            chat.reset()
            print("（历史已清空）")
            continue
        if line.startswith("/temp "):
            chat.temperature = float(line.split()[1])
            print(f"（temperature = {chat.temperature}）")
            continue
        if line == "/greedy":
            chat.greedy = not chat.greedy
            print(f"（greedy = {chat.greedy}）")
            continue
        if line.startswith("/n "):
            chat.n = int(line.split()[1])
            print(f"（每轮最多 {chat.n} token）")
            continue
        if line.startswith("/template "):
            t = line.split()[1]
            if t in ("qa", "continue"):
                chat.template = t
                print(f"（模板 = {t}）")
            continue
        r = chat.ask(line)
        if r["dropped_tokens"]:
            print(f"（⚠️ 上下文超了，丢掉了最早 {r['dropped_tokens']} 个 token "
                  f"≈ {r['dropped_tokens']} 个字）")
        print(f"\n他> {r['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
