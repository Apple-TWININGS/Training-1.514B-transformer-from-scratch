# 尝试用 LibreOffice 若存在则转 PDF/PNG；否则用 python 检查越界与重叠
import pathlib, shutil
from pptx import Presentation
from pptx.util import Emu
p=pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23_已填.pptx")
prs=Presentation(str(p)); s=prs.slides[22]
W,H=prs.slide_width, prs.slide_height
bad=[]
for sh in s.shapes:
    try:
        l,t,w,h=sh.left,sh.top,sh.width,sh.height
    except: continue
    if l is None: continue
    if l<0 or t<0 or l+w>W+9144 or t+h>H+9144:
        bad.append((sh.name, round(Emu(l).inches,2), round(Emu(t).inches,2), round(Emu(w).inches,2), round(Emu(h).inches,2)))
print("out-of-bounds shapes:", bad[:10])
print("slide count:", len(prs.slides))
