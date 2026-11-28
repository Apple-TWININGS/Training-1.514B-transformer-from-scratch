import pathlib
from pptx import Presentation
from pptx.util import Emu
p=pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx")
prs=Presentation(str(p))
for idx in (18,19,20,21,22,23):
    s=prs.slides[idx-1]
    print("="*30,"P",idx,"shapes",len(s.shapes))
    for j,sh in enumerate(s.shapes):
        kind=sh.shape_type
        pos=f"L{Emu(sh.left).inches:.2f},T{Emu(sh.top).inches:.2f},W{Emu(sh.width).inches:.2f},H{Emu(sh.height).inches:.2f}"
        txt=""
        if sh.has_text_frame: txt=sh.text_frame.text.strip().replace("\n"," | ")[:300]
        print(f"  [{j}] {kind} {pos} {('TXT: '+txt) if txt else ''}")
