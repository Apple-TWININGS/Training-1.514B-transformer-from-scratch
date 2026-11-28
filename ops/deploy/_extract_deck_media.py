import pathlib, shutil
from pptx import Presentation
from pptx.util import Emu
p=pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx")
prs=Presentation(str(p))
out=pathlib.Path(".cache/deck_media"); out.mkdir(parents=True,exist_ok=True)
for idx in (18,19,20,21,22,23):
    s=prs.slides[idx-1]
    for sh in s.shapes:
        if sh.shape_type==13:
            img=sh.image
            fn=out/f"slide{idx}_{img.filename or 'img'}.{img.ext}"
            fn.write_bytes(img.blob)
            print(idx, img.filename, img.ext, img.size, "->", fn.name, "pos", round(Emu(sh.left).inches,2), round(Emu(sh.top).inches,2), round(Emu(sh.width).inches,2), round(Emu(sh.height).inches,2))
