# -*- coding: utf-8 -*-
"""建立**故事正典**（合并 docx/doc 版与网页游戏版），并过滤掉代码注释/开发笔记。

为什么要合并两处：`D:\\My Works\\小模型语料` 里是 docx 版散文；`D:\\夜神月` 里既有 docx（更新版）
又有**网页游戏版**（V6 / 第二部 / 陈深的家）——后者的正文在 JS 字符串里，且包含
"李晓是陈深妻子""陈晨是师妹""陈臣的妈妈"这些只在游戏版里出现的设定。

过滤规则（只留"像小说句子"的行）：
    · 长度 ≥ 12，汉字占比 ≥ 0.6
    · 至少有一个句读/引号符号（。！？…；：""「」）
    · 不含开发词（css/px/函数/数组/缓存/加载/兜底/插画/壁纸/适配/日志/路径…）

产物 `story_canon.json`：`[{file, chars, text}]`，只含故事正文，供切样本用。

用法：python ops/_build_story_canon.py --out D:\\my_projects\\_stories
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmlmod
import json
import pathlib
import re
import zipfile

NIGHT = pathlib.Path(r"D:\夜神月")
OLD = pathlib.Path(r"D:\My Works\小模型语料")
CJK = re.compile(r"[\u4e00-\u9fff]")
DEV = ("css", "px", "json", "api", "html", "js ", "函数", "数组", "变量", "缓存", "接口", "字段",
       "加载", "回退", "兜底", "插画", "壁纸", "生成器", "美术资源", "矢量", "适配", "像素",
       "调试", "日志", "路径", "默认值", "参数", "分辨率", "宽高", "缩放", "透明", "渐变",
       "字体", "字号", "颜色值", "动画时长", "性能", "兼容", "版本号", "依赖", "构建")
PUNCT = "。！？…；：、“”「」"

#: 只收故事（其余 docx 是简历/管综/技术笔记，不能进故事块）
STORY_FILES = (
    "陈深的故事V6.html", "陈深的故事第二部.html", "陈深的家.html",
    "新语料 结婚与失去.doc",
    "陈深的故事.docx", "陈深：从代码到人间.docx", "陈远之：我是大模型转世.docx",
    "10个结局.docx", "兄弟.docx", "平行宇宙V2（用这版）.docx", "异步收敛.docx",
    "拉尼亚凯亚.docx", "牛马.docx", "穿越.docx", "第四维风险对冲.docx", "霸总考研实录.docx",
)


def prose_lines(text: str) -> list[str]:
    out = []
    for ln in re.split(r"[\r\n]+", text):
        ln = ln.strip(" \t　")
        if len(ln) < 12:
            continue
        if len(CJK.findall(ln)) / len(ln) < 0.6:
            continue
        low = ln.lower()
        if any(w in low for w in DEV):
            continue
        if not any(ch in ln for ch in PUNCT):
            continue
        out.append(ln)
    return out


def docx_text(p: pathlib.Path) -> str:
    with zipfile.ZipFile(p) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    return htmlmod.unescape(re.sub(r"<[^>]+>", "", xml))


def doc_text(p: pathlib.Path) -> str:
    data = p.read_bytes()
    best = ""
    for enc in ("utf-16-le", "gb18030", "utf-8"):
        s = data.decode(enc, errors="ignore")
        lines = [ln.strip() for ln in re.split(r"[\r\n\x00-\x08\x0b-\x1f]+", s)]
        cand = "\n".join(ln for ln in lines if len(ln) >= 8 and
                         len(CJK.findall(ln)) / max(1, len(ln)) >= 0.4)
        if len(cand) > len(best):
            best = cand
    return best


def js_text(p: pathlib.Path) -> str:
    raw = p.read_text(encoding="utf-8", errors="replace")

    def u(m: re.Match) -> str:
        try:
            return chr(int(m.group(1), 16))
        except ValueError:
            return " "

    raw = re.sub(r"\\u([0-9a-fA-F]{4})", u, raw)
    raw = raw.replace("\\n", "\n").replace("\\t", " ").replace('\\"', '"')
    raw = re.sub(r"<[^>]{0,400}>", "\n", raw)
    return re.sub(r"[A-Za-z0-9_$'\"`\\{}\[\]()<>;=+|&*/%!?:,.#@~^\-]+", "\n", raw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\my_projects\_stories")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    docs, seen, total = [], set(), 0
    for base, tag in ((NIGHT, "夜神月"), (OLD, "小模型语料")):
        for name in STORY_FILES:
            p = base / name
            if not p.is_file():
                continue
            try:
                if name.endswith(".html"):
                    text = js_text(p)
                    kind, unit = "网页游戏（JS）", "行"
                elif name.endswith(".docx"):
                    text = docx_text(p)
                    kind, unit = "docx", "行"
                else:
                    text = doc_text(p)
                    kind, unit = "doc", "行"
            except (zipfile.BadZipFile, OSError) as exc:
                print(f"  ✗ {tag}/{name}: {type(exc).__name__}")
                continue
            lines = []
            for ln in prose_lines(text):
                h = hashlib.md5(ln.encode("utf-8")).hexdigest()
                if h in seen:                     #: 同一句在不同版本里出现只留一次
                    continue
                seen.add(h)
                lines.append(ln)
            if not lines:
                print(f"  · {tag}/{name}: 过滤后没有散文行（{kind}）")
                continue
            body = "\n".join(lines)
            docs.append({"file": f"{tag}/{name}", "kind": kind, "chars": len(body), "text": body})
            total += len(body)
            print(f"  {tag}/{name:30s} {kind:12s} {len(body):>8,} 字符 · {len(lines):>5,} 行")

    (out / "story_canon.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(docs)} 篇 · 合计 {total:,} 字符（≈{total/1.5/1000:.0f}k token） → {out/'story_canon.json'}")
    blob = "\n".join(d["text"] for d in docs)
    print("关键设定是否抽到：", {k: blob.count(k) for k in ("师妹", "妻子", "李晓", "陈晨", "陈臣", "姚班", "老姚", "夜神月")})
    print("\n--- 散文抽样 ---")
    print(blob[:260])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
