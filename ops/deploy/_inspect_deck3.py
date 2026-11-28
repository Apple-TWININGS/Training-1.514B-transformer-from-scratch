import pathlib, zipfile
from pptx import Presentation
from pptx.util import Emu
p=pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx")
prs=Presentation(str(p))
s=prs.slides[22]
print("P23 shapes:",len(s.shapes))
for j,sh in enumerate(s.shapes):
    txt=sh.text_frame.text.strip() if sh.has_text_frame else ""
    print(f"[{j}] type={sh.shape_type} L{Emu(sh.left).inches:.2f} T{Emu(sh.top).inches:.2f} W{Emu(sh.width).inches:.2f} H{Emu(sh.height).inches:.2f} TXT={txt!r}")
print("\n=== media files ===")
with zipfile.ZipFile(p) as z:
    for n in z.namelist():
        if n.startswith("ppt/media/"):
            info=z.getinfo(n)
            print(n, round(info.file_size/1e6,2),"MB")
