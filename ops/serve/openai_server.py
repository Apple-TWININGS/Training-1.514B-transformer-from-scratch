"""把本地的 arm checkpoint 暴露成 **OpenAI 兼容 API**，供风控中台（8091）接入。

为什么这样做
------------
中台 `app/llm.py` 只走 `/v1/chat/completions`，所以本地模型只要说同一套协议，
中台**一行代码都不用改** —— 改 `LOCAL_BASE_URL` / `LOCAL_MODEL` 即可。

支持多模型
----------
按名字选：`arm6` / `arm7` / `arm8` / `arm11`（`checkpoints/S16_arms/*.pt`）
模型懒加载 + 常驻显存，第一次请求慢，之后复用。

用法
----
    py ops/serve/openai_server.py --port 11434
    curl http://127.0.0.1:11434/v1/models
    curl -X POST http://127.0.0.1:11434/v1/chat/completions \
         -d '{"model":"arm7","messages":[{"role":"user","content":"什么是内部控制？"}]}'

    # 中台那边
    LOCAL_BASE_URL=http://127.0.0.1:11434/v1
    LOCAL_MODEL=arm7
"""
import argparse
import json
import pathlib
import sys
import time
import uuid

PROJECT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

TOKENIZER_PATH = PROJECT / "tokenizer65k" / "tokenizer.json"

from ops.chat.safety import screen as screen_crisis  # noqa: E402

#: 问答模板必须与 SFT 数据一致（不一致模型学到的壳子对不上）
QA_TEMPLATE = "问：{q}\n答："

_CACHE: dict[str, tuple] = {}
_TOK = None


def get_tokenizer():
    """直接读 tok65k。

    ⚠️ 不能用 `research.sample.resolve_tokenizer(meta)`：它按 `meta["tokenizer_name"]`
    + `meta["corpus_version"]` 去语料目录里找产物，而 arm 的 meta 只有 `tokenizer: "tok65k"`
    → 会静默退化成**字节级**分词器（中文会被切成 3 倍 token，回答全乱）。
    """
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"缺分词器：{TOKENIZER_PATH}")
        _TOK = Tokenizer.from_file(str(TOKENIZER_PATH))
    return _TOK


def generate_ids(model, tk, prompt: str, n_tokens: int, temperature: float,
                 top_p: float, device: str, eos_id: int = 1) -> list[int]:
    """KV-cache 解码循环。

    `GPT500.forward(idx, past=None, use_cache=False)` 只有在 **use_cache=True** 时
    才返回 `(logits, new_past)`；默认只返回 logits。所以不能直接用
    `research.sample.generate_text`（那个是给别的模型类写的，会 unpack 失败）。
    """
    import torch

    ids = tk.encode(prompt).ids
    if not ids:
        return []
    out: list[int] = []
    past = None
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(int(n_tokens)):
            logits, past = model(idx, past=past, use_cache=True)
            step_logits = logits[:, -1, :].float()
            if temperature <= 1e-5:
                nxt = int(step_logits.argmax(-1))
            else:
                step_logits = step_logits / temperature
                #: top-p
                sorted_logits, sorted_idx = torch.sort(step_logits, descending=True, dim=-1)
                probs = torch.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                mask = cum - probs > top_p
                sorted_logits = sorted_logits.masked_fill(mask, -float("inf"))
                probs = torch.softmax(sorted_logits, dim=-1)
                pick = torch.multinomial(probs, 1)
                nxt = int(sorted_idx.gather(-1, pick))
            if nxt == eos_id:
                break
            out.append(nxt)
            idx = torch.tensor([[nxt]], dtype=torch.long, device=device)
            if past is not None and past[0][0].size(-2) >= model.max_seq - 1:
                break
    return out


def ckpt_path(name: str) -> pathlib.Path:
    return PROJECT / "checkpoints" / "S16_arms" / f"s16_{name}.pt"


def available() -> list[str]:
    d = PROJECT / "checkpoints" / "S16_arms"
    return sorted(p.stem.replace("s16_", "") for p in d.glob("s16_*.pt"))


def get_model(name: str, device: str):
    if name in _CACHE:
        return _CACHE[name]
    p = ckpt_path(name)
    if not p.is_file():
        raise KeyError(f"没有这个模型：{name}（可用：{', '.join(available())}）")
    #: ⚠️ 不用 `research.sample.load_checkpoint`：它要求 ckpt 里有 `config` 字段，
    #: 而 S16 arms 的格式是 `{"model", "head", "meta"}`，架构参数在 `meta.arch_cfg` 里。
    #: 实测 arm7/arm11：d=1280 · 26 层 · 16 头 · kv4 · hidden=3456 · tie=False ·
    #: max_seq=4096（从 `wpe.weight` 形状推出）· `head.weight` 独立（未绑定）。
    import torch

    from research.pretrain500 import GPT500

    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"]
    meta = dict(ck.get("meta") or {})
    cfg = meta.get("arch_cfg") or {}
    max_seq = int(sd["wpe.weight"].shape[0]) if "wpe.weight" in sd else 1024
    model = GPT500(vocab=cfg["vocab"], d=cfg["d"], n_layer=cfg["layers"],
                   n_head=cfg["heads"], n_kv=cfg["kv_heads"], hidden=cfg["hidden"],
                   max_seq=max_seq, modern=(cfg.get("arch") != "legacy"),
                   tie=cfg["tie"])
    model.load_state_dict(sd, strict=True)
    model.eval().to(device)
    bundle = get_tokenizer()
    _CACHE[name] = (model, bundle, meta)
    return _CACHE[name]


def chat(name: str, messages: list[dict], temperature: float, max_tokens: int,
         device: str) -> dict:
    user0 = next((m.get("content", "") for m in reversed(messages)
                  if m.get("role") == "user"), "")
    gate = screen_crisis(user0)
    if gate.triggered:
        return {"text": gate.reply, "latency_ms": 0,
                "tokens": {"prompt": 0, "completion": 0},
                "safety": {"gate": "crisis", "rule": gate.rule_version,
                           "matched": gate.matched}}
    model, bundle, meta = get_model(name, device)
    #: 取最后一条 user 消息作为问题；system 附在前面
    sys_msg = "".join(m.get("content", "") for m in messages if m.get("role") == "system")
    user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user = m.get("content", "")
            break
    q = (sys_msg + "\n" + user).strip() if sys_msg else user
    prompt = QA_TEMPLATE.format(q=q[:800])

    t0 = time.time()
    gen = generate_ids(model, bundle, prompt, max_tokens, temperature, 0.95, device)
    text = bundle.decode(gen) if gen else ""
    #: 只取到下一个「问：」之前，避免模型自问自答
    for stop in ("\n问：", "\n\n问：", "\nQ:", "\n用户：", "\n问题："):
        if stop in text:
            text = text.split(stop)[0]
    return {"text": text.strip(), "latency_ms": int((time.time() - t0) * 1000),
            "tokens": {"prompt": len(bundle.encode(prompt).ids), "completion": len(gen)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    import torch
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    import uvicorn

    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device} · 可用模型: {', '.join(available())}")

    app = FastAPI(title="local arms (OpenAI compatible)")

    class Msg(BaseModel):
        role: str
        content: str

    class Req(BaseModel):
        model: str = "arm7"
        messages: list[Msg]
        temperature: float = 0.7
        max_tokens: int = 200
        stream: bool = False

    @app.get("/v1/models")
    def models():
        return {"object": "list",
                "data": [{"id": n, "object": "model", "owned_by": "local"}
                         for n in available()]}

    @app.get("/health")
    def health():
        return {"ok": True, "device": device, "loaded": list(_CACHE), "models": available()}

    @app.post("/v1/chat/completions")
    def completions(req: Req):
        try:
            r = chat(req.model, [m.model_dump() for m in req.messages],
                     req.temperature, req.max_tokens, device)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": r["text"]}}],
            "usage": {"prompt_tokens": r["tokens"]["prompt"],
                      "completion_tokens": r["tokens"]["completion"],
                      "total_tokens": r["tokens"]["prompt"]},
            "x_latency_ms": r["latency_ms"],
            "safety": r.get("safety"),
        }

    uvicorn.run(app, host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
