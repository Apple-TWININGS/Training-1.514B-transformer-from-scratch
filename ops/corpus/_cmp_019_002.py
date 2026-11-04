# -*- coding: utf-8 -*-
"""比对 019 与 002 的文件清单：019 上哪些是 002 的副本（可安全删）、哪些是独有（要搬）。"""
from pathlib import Path


def load(p: Path) -> dict[str, int]:
    """清单每行形如 `arms/1347767029 sftXL-xlv5.pt`（前缀是目录，后面才是大小+相对路径）。"""
    out = {}
    for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        ln = ln.strip()
        if not ln or " " not in ln:
            continue
        head, _, rest = ln.partition(" ")
        d, _, size = head.rpartition("/")
        name, _, _ = rest.rpartition(" ")
        try:
            out[f"{d}/{name}" if d else name] = int(size)
        except ValueError:
            continue
    return out


a = load(Path(r"D:\_m019.txt"))
b = load(Path(r"D:\_m002.txt"))
print("019 文件数", len(a), "合计", f"{sum(a.values())/1e9:.2f} GB")
print("002 文件数", len(b), "合计", f"{sum(b.values())/1e9:.2f} GB")

only_a = {k: v for k, v in a.items() if k not in b}
diff = {k: (v, b[k]) for k, v in a.items() if k in b and b[k] != v}
same = {k: v for k, v in a.items() if k in b and b[k] == v}
print(f"\n完全相同(可删) {len(same)} 个 / {sum(same.values())/1e9:.2f} GB")
print(f"只能 019 有 {len(only_a)} 个 / {sum(only_a.values())/1e9:.2f} GB")
print(f"同名不同大小 {len(diff)} 个")

print("\n--- 019 独有（前 40，按大小） ---")
for k, v in sorted(only_a.items(), key=lambda kv: -kv[1])[:40]:
    print(f"  {v/1e6:9.1f} MB  {k}")
print("\n--- 同名不同大小（前 15） ---")
for k, (x, y) in sorted(diff.items(), key=lambda kv: -kv[1][0])[:15]:
    print(f"  019={x/1e6:8.1f}MB  002={y/1e6:8.1f}MB  {k}")
Path(r"D:\_only019.txt").write_text("\n".join(f"{v} {k}" for k, v in only_a.items()), encoding="utf-8")
print("\n独有清单写到 D:\\_only019.txt")
