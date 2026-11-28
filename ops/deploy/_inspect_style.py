import pathlib, re
from pptx import Presentation
from pptx.util import Emu
p=pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx")
prs=Presentation(str(p))
def dump_run(r):
    f=r.font
    col=None
    try: col=f.color.rgb
    except: pass
    return f"font={f.name} sz={f.size.pt if f.size else None} b={f.bold} color={col}"
for idx in (19,23):
    s=prs.slides[idx-1]
    print("="*20,"P",idx)
    for j,sh in enumerate(s.shapes):
        if not sh.has_text_frame: continue
        for para in sh.text_frame.paragraphs:
            for r in para.runs:
                if r.text.strip():
                    print(f"[{j}] {r.text[:40]!r} {dump_run(r)}")
                    break
