from pptx import Presentation
from pptx.util import Emu
p=r"C:\Users\夜神月GSK\Desktop\风控合规审计一体化中台与自研1.5B大模型_路演版_终版_填P23.pptx"
prs=Presentation(p)
for idx,ids in [(18,[7,8,31,32]),(23,[3,7,11]),(19,[3])]:
    s=prs.slides[idx-1]
    print("="*10,"P",idx)
    for j in ids:
        sh=s.shapes[j]
        f=None; l=None
        try:
            f=sh.fill
            fc=f.fore_color.rgb if f.type==1 else None
        except Exception as ex: pass
        try:
            lc=sh.line.color.rgb
            lw=sh.line.width.pt if sh.line.width else None
        except: lc=None; lw=None
        print(j, sh.shape_type, "fill_type", getattr(sh.fill,"type",None), "fg", fg if False else "", "line", lc, lw, "auto", getattr(sh,"auto_shape_type",None))
