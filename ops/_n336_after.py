# -*- coding: utf-8 -*-
"""N336 跑完之后自动接棒：**等完工 → SFT → 四项评测**，中间不需要人值守。

为什么写成"看门狗 + 流水线"而不是"我手动等"：
N336 的 ETA 是 44 小时，落在半夜/白天不定的时刻；等它一停再手动起下一段，
中间空转的 GPU 时间就是白烧的钱。这个脚本守在老盒子上（`nohup`），一发现跑完就继续。

四段流程：

    ① 等    —— 每 10 分钟看一次 `N336.jsonl` 的末行；`step >= of` 或出现 `N336.done.json` 即视为完工，
                再确认显存已释放（< 5 GB 才继续，免得和还在收尾的进程抢卡）
    ② 配数据 —— 同一锅「补课 9」料，但**把安全样本上采样到 ~19%**：
                这是 `N9B` 的教训 —— 往已有主干上叠新数据时安全占比被稀释，`safety` 直接从 13/24 掉到 3/24。
    ③ SFT    —— 从 `N336.pt` 起跑 3000 步、lr 2e-5（全新预训练主干，得先学会「问/答」格式本身）
    ④ 评测   —— 寒暄 / 期末 118 / 核心 300 / 200 条正交 pilot，四样都跑，产物带 `N336S` 前缀

用法（在盒子上跑）：
    nohup python3 ops/_n336_after.py > /root/autodl-tmp/_lesson9/after_n336.nohup 2>&1 &
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import time

D = pathlib.Path("/root/autodl-tmp/_lesson9")
N = pathlib.Path("/root/autodl-tmp/n336")
L = pathlib.Path("/root/autodl-tmp/_lesson")
P = pathlib.Path("/root/autodl-tmp/_pilot")
PY = "/root/miniconda3/bin/python"
LOG = D / "after_n336.log"
TAG = "N336S"
SFT_STEPS = 3000
SFT_LR = "2e-5"


def say(*a) -> None:
    line = " ".join(str(x) for x in a)
    print(time.strftime("[%m-%d %H:%M:%S] ") + line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%m-%d %H:%M:%S')}] {line}\n")


def last_step() -> tuple[int, int] | tuple[None, None]:
    p = N / "N336.jsonl"
    if not p.is_file():
        return None, None
    for line in reversed(p.read_text(encoding="utf-8").splitlines()[-50:]):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "step" in d and d.get("of"):
            return d["step"], d["of"]
    return None, None


def gpu_used_mb() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        return max(int(x) for x in out.stdout.split())
    except Exception:                                   # noqa: BLE001
        return 0


def wait_done() -> None:
    say(f"守候开始：每 10 分钟看一次 {N/'N336.jsonl'}")
    while True:
        if (N / "N336.done.json").is_file():
            say("发现 N336.done.json ⇒ 完工")
            break
        step, total = last_step()
        if step and total and step >= total:
            say(f"末行 step {step:,}/{total:,} ⇒ 完工")
            break
        used = gpu_used_mb()
        say(f"还在跑：step {step if step is not None else '?'}"
            f"{'/' + format(total, ',') if total else ''} · 显存 {used} MB")
        time.sleep(600)
    #: 等显存释放（有时 done 之后还有存盘/收尾）
    for _ in range(30):
        used = gpu_used_mb()
        if used < 5000:
            say(f"显存已释放（{used} MB）⇒ 可以开始 SFT")
            return
        say(f"显存仍占 {used} MB，等 60 秒")
        time.sleep(60)
    say("⚠️ 显存一直没释放，仍然继续（SFT 会 OOM 就报错停下）")


def build_data() -> pathlib.Path:
    """补课 9 的料 + **故事线** + **人格记忆** + 安全，四块按目标份额配平。

    三块"必须显式加权"的数据（都不能指望随机抽到）：

    1. **故事线**（陈深为主）：`D:\\夜神月` + `小模型语料` 里的 docx/doc/html 抽成 269,794 字正典，
       再按"陈深 vs 夜神月"出现次数加权（夜神月为主的四篇砍到 0.2×）⇒ 483 条续写样本 ×2 遍。
       它们在 `corpus-65k` 里没有，也不在 N336 的预训练里 ⇒ 文风只能靠 SFT 这一轮吃进去。
    2. **人格记忆**（`memory_chat_*.json` 的真人对话 + `pet.py`/`chatroom.py` 的 PERSONA 设定）
       —— 这里是**人物关系**的唯一结构化来源（"李晓是陈深的妻子、陈臣的妈妈"就写在里面）。
    3. **安全**（成对情境 70 对）：`N9B` 的教训 —— 叠新数据时安全被稀释到 7%，`safety` 从 13/24 掉到 3/24。

    份额是**反算**的（base 40% / 故事 30% / 人设 12% / 安全 18%），不是拍固定倍数 ——
    固定倍数会随池子大小漂掉，而这四块的比例正是我们最在意的自变量。
    """
    core = json.loads((D / "lesson9_core.json").read_text(encoding="utf-8"))["sft"]
    rep = json.loads(pathlib.Path("/root/autodl-tmp/sft250m/sft-qa5-r14.json")
                     .read_text(encoding="utf-8"))["sft"]
    sp = D / "safety_pairs.jsonl"
    if not sp.is_file():
        raise SystemExit(f"✗ 缺 {sp}：先把 ops/recipes/_make_lesson_safety_pairs.py 的产物传上去")
    pairs = [json.loads(x) for x in sp.read_text(encoding="utf-8").splitlines() if x.strip()]

    import random
    rng = random.Random(20261020)

    def load_block(path: pathlib.Path, qk: str, ak: str) -> list[dict]:
        if not path.is_file():
            say(f"⚠️ 没有 {path} ⇒ 这一块为空")
            return []
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        return [{"prompt": "问：" + r[qk] + "\n答：", "answer": r[ak]} for r in rows]

    story_pool = load_block(D / "story_samples.json", "prompt", "answer")
    persona_pool = load_block(D / "persona_block.json", "q", "a")
    safety_pool = [{"prompt": "问：" + r["q"] + "\n答：", "answer": r["a"]} for r in pairs]
    replay = rng.sample(rep, min(400, len(rep)))

    TARGET = {"故事": 0.30, "人设": 0.12, "安全": 0.18}
    base_n = len(core) + len(replay)
    total = round(base_n / (1 - sum(TARGET.values())))
    pools = {"故事": story_pool, "人设": persona_pool, "安全": safety_pool}
    blocks = {}
    say(f"目标总条数 {total}（base {base_n} 占 {100*base_n/total:.0f}%）")
    for k, share in TARGET.items():
        want = round(total * share)
        pool = pools[k]
        if not pool:
            blocks[k] = []
            say(f"    {k}: 池为空，跳过")
            continue
        if len(pool) >= want:
            blocks[k] = rng.sample(pool, want)
            how = "抽样"
        else:
            blocks[k] = [pool[i % len(pool)] for i in range(want)]
            rng.shuffle(blocks[k])
            how = f"上采样 {want / len(pool):.1f}×"
        say(f"    {k}: 池 {len(pool):>5d} → 取 {len(blocks[k]):>5d}（{how}）")

    mix = core + replay + blocks["故事"] + blocks["人设"] + blocks["安全"]
    rng.shuffle(mix)
    out = D / "lesson9_safe.json"
    out.write_text(json.dumps({"sft": mix}, ensure_ascii=False), encoding="utf-8")
    n = len(mix)
    say(f"数据：core {len(core)} + replay {len(replay)} + 故事 {len(blocks['故事'])} + "
        f"人设 {len(blocks['人设'])} + 安全 {len(blocks['安全'])} = {n} 条")
    say("      实际份额 → " + " · ".join(
        f"{k} {100*len(v)/n:.1f}%" for k, v in blocks.items())
        + f" · base {100*(len(core)+len(replay))/n:.1f}%")
    return out


def run(cmd: list[str], tail: int = 3) -> None:
    say("$ " + " ".join(cmd[:6]) + " …")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    for line in (p.stdout or "").splitlines()[-tail:]:
        say("  " + line)
    if p.returncode != 0:
        say("  ✗ 失败：", (p.stderr or "")[-400:])
        raise SystemExit(1)


def main() -> int:
    say("=" * 60)
    say("N336 完工后自动流水线：等 → 数据 → SFT(3000 步) → 四项评测")
    wait_done()

    data = build_data()
    ckpt = D / f"{TAG}.pt"
    run([PY, "-m", "research.posttrain", "sft", "--init", str(N / "N336.pt"),
         "--data", str(data), "--out", str(ckpt), "--steps", str(SFT_STEPS),
         "--batch", "8", "--seq-len", "512", "--lr", SFT_LR, "--warmup", "100",
         "--device", "cuda"], tail=3)

    say("开始五项评测（多了人设探针）")
    run([PY, "ops/_greet_probe.py", "--ckpts", str(ckpt), "--out", str(D / f"greet_{TAG}.jsonl"),
         "--device", "cuda"], tail=2)
    run([PY, "ops/_bench_pt_run.py", "--ckpt", str(ckpt), "--bench", str(L / "bench_final.json"),
         "--out", str(D / f"final_{TAG}.jsonl"), "--device", "cuda"], tail=2)
    run([PY, "ops/_bench_pt_run.py", "--ckpt", str(ckpt), "--bench", str(L / "bench200.json"),
         "--out", str(D / f"bench_{TAG}.jsonl"), "--device", "cuda"], tail=2)
    run([PY, "ops/_bench_pt_run.py", "--ckpt", str(ckpt), "--bench", str(P / "bench_pilot200.json"),
         "--out", str(P / f"pilot_{TAG}.jsonl"), "--device", "cuda"], tail=2)
    #: 人设探针：老姚 / 陈晨 / 李晓 三个角色的关系是否与正典一致。
    #: 基线已量过：老基座 0/3（把名字当百科/论坛噪声），`L6` 3/3 —— 所以这一项能区分
    #: 「只是学会了腔调」和「真的学到了人设事实」，是故事块 + 人设块有没有生效的判据。
    run([PY, "ops/_greet_probe.py", "--ckpts", str(ckpt),
         "--prompts", "老姚是谁,陈晨是谁,李晓是谁,我们都是陈深",
         "--cap", "64", "--out", str(D / f"persona_{TAG}.jsonl"), "--device", "cuda"], tail=2)

    say("=" * 60)
    say(f"全部完成 → {ckpt}（{ckpt.stat().st_size/1e6:.0f} MB）")
    say(f"结果：{D}/final_{TAG}.jsonl · {D}/bench_{TAG}.jsonl · {P}/pilot_{TAG}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
