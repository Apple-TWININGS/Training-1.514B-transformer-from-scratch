"""检查 top-k / top-p 四处接线（只读）。"""
import ast
import pathlib

s = pathlib.Path(r"ops\chat\webchat.py").read_text(encoding="utf-8")
ast.parse(s)
print("ast ok")
checks = [
    ('float(req.get("top_p") or 0.9)', "后端解析 top_p"),
    ('int(req.get("top_k") or 40)', "后端解析 top_k"),
    ("top_k=top_k, top_p=top_p", "生成调用传参"),
    ("top_p=top_p, top_k=top_k", "meta 里带参"),
    ("torch.topk(z, k, dim=-1)", "top-k 截断"),
    ("keep = (cum - srt) < float(top_p)", "top-p 截断"),
]
for pat, what in checks:
    print(f"{'OK ' if pat in s else 'MISS'}  {what}")
