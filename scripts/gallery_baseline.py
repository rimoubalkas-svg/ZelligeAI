import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
out=Path('outputs/baseline')
labels=['Étoiles bleues et blanches','Vert émeraude et blanc','Étoiles à huit branches','Mur de cour','Turquoise et or','Entrelacs et symétrie radiale']
canvas=Image.new('RGB',(1360,2020),'#06243a')
draw=ImageDraw.Draw(canvas)
def write(x,y,label,size,color='white'):
    draw.text((x,y),label,font=ImageFont.truetype('arial.ttf',size),fill=color)
write(30,17,'ZelligeAI    /    Stable Diffusion 1.5    ·    Référence sans LoRA',32)
write(30,64,'512 × 512     •     PNDM     •     25 étapes     •     Guidage 7,5     •     Chaque paire de rangées reprend les mêmes prompts',20,'#75d5c6')
for i,label in enumerate(labels,1):
    for j,seed in enumerate([42,123]):
        x=30+(i-1)%3*440
        y=115+((i-1)//3*2+j)*474
        p=out/f'p{i:02}_s{seed}.png'
        write(x,y,f'{i:02}   {label}',20,'#ffda93')
        write(x+343,y,f'Seed {seed}',17)
        if p.exists():canvas.paste(Image.open(p).resize((420,420),Image.Resampling.LANCZOS),(x,y+31))
canvas.save(out/'galerie.jpg',quality=96)
