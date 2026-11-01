import argparse, os, time, torch, torch.distributed as dist, torch.nn.functional as F
from models.gpt import GPT, GPTConfig

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--bs", type=int, default=6)
ap.add_argument("--seq", type=int, default=2048)
a = ap.parse_args()

rank = int(os.environ.get("RANK", 0)); world = int(os.environ.get("WORLD_SIZE", 1))
local = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local); dist.init_process_group(backend="nccl")

cfg = GPTConfig(vocab_size=65536, n_layer=23, n_head=16, n_embd=2048, block_size=a.seq)
model = torch.nn.parallel.DistributedDataParallel(GPT(cfg).cuda(), device_ids=[local])
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
x = torch.randint(0, 65536, (a.bs, a.seq), device="cuda")
y = torch.randint(0, 65536, (a.bs, a.seq), device="cuda")
t0 = 0.0
for it in range(a.steps):
    if it == 2:
        torch.cuda.synchronize(); t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
torch.cuda.synchronize(); el = time.time() - t0
per = (a.steps - 2) * a.bs * a.seq / el; tot = per * world
if rank == 0:
    print(f"每卡 {per:,.0f} tok/s · 合计 {tot:,.0f} tok/s · 峰值 {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    print(f"30B ≈ {30e9/tot/86400:.1f} 天 · 20B ≈ {20e9/tot/86400:.1f} 天")
dist.destroy_process_group()