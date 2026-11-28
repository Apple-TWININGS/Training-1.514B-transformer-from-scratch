import pathlib
from pptx import Presentation
p=pathlib.Path(r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx")
prs=Presentation(str(p))
out=pathlib.Path(".cache/deck_media"); out.mkdir(parents=True,exist_ok=True)
for idx in (18,19,20,21,22):
    s=prs.slides[idx-1]; k=0
    for sh in s.shapes:
        if sh.shape_type==13:
            k+=1; img=sh.image
            fn=out/f"slide{idx}_pic{k}.{img.ext}"
            fn.write_bytes(img.blob); print(fn.name, img.size)
