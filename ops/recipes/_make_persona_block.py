# -*- coding: utf-8 -*-
"""从 Agent 的人格资料里造「人设块」：人格对话 + 人格设定问答。

两块来源：

    ① 人格对话 —— `Professional Agent/logs/chat/memory_chat_*.json`（每份是一串
       `{"role": "user"/"assistant", "content": ...}` 的真人对话，带动作描写，质量很高）。
       按相邻 user→assistant 配对，转成「问/答」样本。
    ② 人格设定 —— `pet.py` 的 `PERSONA_TAG` / `PERSONA`（如 `'li_xiao': ('李晓', '你是李晓，陈深的妻子…')`）
       与 `chatroom.py` 的 `"陈晨": "你是陈晨，陈深的师妹…"`。转成三条问答：
         「你是谁？」→ 自述；「X 是谁？」→ 设定；「你身边都有谁？」→ 名单。

为什么值得单独一块：`L6` 把「老姚=推理工程师/清华姚班」答对了，但把李晓/陈晨答错 ——
而这两条**正确的设定就写在这些文件里**（`li_xiao` 标签直写"陈深的妻子"）。它们比小说正文
更"结构化"：直接给出关系，是补人设最省的数据。

用法：python ops/recipes/_make_persona_block.py --out D:\\my_projects\\_stories\\persona_block.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

AGENT = pathlib.Path(r"D:\my_projects\Professional Agent")
#: 用户随消息发来的那份（附件副本），与 logs/chat 下的同族
EXTRA = [pathlib.Path(r"C:\Users\wangx37\.dsh\attachments\v1\files\a8"
                      r"\a89a9296ccc5d5c2dc0151b944cc10461d7ddf0752fae6effa59a60f8f9e02e8"
                      r"\memory_chat_lao_yao.json")]


def load_chat_pairs(paths: list[pathlib.Path]) -> list[dict]:
    out = []
    for p in paths:
        if not p.is_file():
            continue
        try:
            rows = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        except json.JSONDecodeError:
            continue
        if isinstance(rows, dict):
            rows = rows.get("messages") or rows.get("rows") or []
        msgs = [(r.get("role"), str(r.get("content") or "")) for r in rows if isinstance(r, dict)]
        for (r1, c1), (r2, c2) in zip(msgs, msgs[1:]):
            if r1 == "user" and r2 == "assistant" and len(c1) > 4 and len(c2) > 8:
                out.append({"bucket": "persona_chat", "q": c1.strip(), "a": c2.strip(),
                            "src": p.name})
    return out


def load_personas() -> list[dict]:
    """从两个 py 文件里抽人格标签与设定。"""
    found: dict[str, dict] = {}
    pet = (AGENT / "pet.py").read_text(encoding="utf-8", errors="ignore")
    for m in re.finditer(r"'(\w+)':\s*'([^']{2,24})'", pet):
        key, tag = m.group(1), m.group(2)
        if any(k in tag for k in ("陈深", "监护人", "兄弟", "学弟", "师妹", "妻子", "烟火", "姚班")):
            found.setdefault(key, {})["tag"] = tag
    for m in re.finditer(r"'(\w+)':\s*\(\s*'([^']{1,8})'\s*,\s*'([^']{30,600})'", pet):
        key, name, desc = m.group(1), m.group(2), m.group(3)
        found.setdefault(key, {}).update({"name": name, "desc": desc})
    room = (AGENT / "chatroom.py").read_text(encoding="utf-8", errors="ignore")
    for m in re.finditer(r'"([\u4e00-\u9fff]{2,4})":\s*"你是([\u4e00-\u9fff]{2,4})[，,]([^"]{20,600})"', room):
        name, desc = m.group(1), f"你是{m.group(2)}，{m.group(3)}"
        found.setdefault(f"room_{name}", {}).update({"name": name, "desc": desc})

    rows = []
    roster = []
    for key, v in found.items():
        name = v.get("name") or key
        desc = (v.get("desc") or "").strip()
        tag = v.get("tag") or ""
        if not desc:
            continue
        roster.append(f"{name}（{tag}）" if tag else name)
        rows.append({"bucket": "persona_id", "q": f"{name}是谁？",
                     "a": desc if desc.startswith("你是") else f"{name}：{desc}"})
        rows.append({"bucket": "persona_id", "q": f"说说{name}吧。",
                     "a": desc.replace("你是", "", 1).strip()})
    if roster:
        rows.append({"bucket": "persona_id", "q": "你身边都有谁？",
                     "a": "主要是这些：" + "、".join(roster) + "。"})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\my_projects\_stories\persona_block.json")
    a = ap.parse_args()

    paths = sorted(AGENT.glob("logs/chat/memory_chat*.json")) + EXTRA
    chats = load_chat_pairs(paths)
    personas = load_personas()
    rows = chats + personas

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows}, ensure_ascii=False), encoding="utf-8")
    print(f"人格对话 {len(chats)} 条（来自 {len(paths)} 份 memory_chat）+ 人格设定 {len(personas)} 条"
          f" = {len(rows)} 条 → {out}")
    print("\n--- 设定问答抽样 ---")
    for r in personas[:4]:
        print(f"  Q: {r['q']}\n  A: {r['a'][:160]}")
    print("\n--- 对话抽样 ---")
    for r in chats[:2]:
        print(f"  Q: {r['q'][:90]}\n  A: {r['a'][:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
