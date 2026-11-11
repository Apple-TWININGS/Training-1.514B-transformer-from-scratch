# -*- coding: utf-8 -*-
"""prompt-lookup 冒烟：抄写型提示（RAG/合同场景）下测接受率与加速比。"""
import sys
import time

import torch

sys.path.insert(0, "/root/repo")
from ops.chat.prompt_lookup import greedy, lookup, spec_lookup   # noqa: E402
from ops.chat.spec_decode import build_draft, load_ckpt          # noqa: E402
from ops.tok.unified import get                                  # noqa: E402

CKPT = "/root/autodl-tmp/ckpt_31b_v2/latest.pt"
CONTEXT = (
    "根据公司《费用报销管理办法》：员工出差前应提前三个工作日提交出差申请，"
    "经部门负责人审批后报财务部备案；出差结束后十个工作日内提交报销单，"
    "并附发票原件、行程单与审批单。"
)
PROMPTS = [
    CONTEXT + "\n请复述上述审批流程。",
    CONTEXT + "\n出差结束后多少个工作日内要提交报销单？",
]
N_NEW = 40


def main():
    u = get()
    torch.set_num_threads(16)
    arch, vocab, sd, step = load_ckpt(CKPT)
    target = build_draft(arch, vocab, sd, arch["n_layer"])[0]
    print(f"target {arch['n_layer']} 层 · ckpt step {step:,}\n")

    tot_g = tot_s = 0.0
    for p in PROMPTS:
        ids = u.encode(p)
        print(f"提示 {len(ids)} token")
        print("  " + p.splitlines()[-1])

        out_g, tg = greedy(target, ids, N_NEW, "cpu")
        out_s, ts, acc, nprop, nfwd = spec_lookup(target, ids, N_NEW, k=4, device="cpu")
        tot_g += tg
        tot_s += ts
        same = out_g == out_s
        print(f"  基线 {tg:.2f}s ({N_NEW/tg:.2f} tok/s) · 推测 {ts:.2f}s ({N_NEW/ts:.2f} tok/s) "
              f"· 接受率 {100*acc:.1f}%（{nprop} 提案 / {nfwd} 次 target 前向）· 一致 {same}")
        print("  输出:", u.decode(out_g)[:100].replace("\n", " "))
        print()

    print(f"合计：基线 {tot_g:.2f}s · 推测 {tot_s:.2f}s · 加速 {tot_g/tot_s:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
