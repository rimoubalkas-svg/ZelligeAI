from collect import *
from PIL import ImageOps
def source(i):
    return next((p for p in [D/'raw'/f'large{i}.jpg',C/f'large{i}.jpg',D/'raw'/f'{i}.jpg'] if p.exists()),None)
def crop(i,box):
    im=ImageOps.exif_transpose(Image.open(source(i))).convert('RGB')
    w,h=im.size
    x,y,z=box
    s=round(min(w,h)*z)
    a=max(0,min(w-s,round(w*x-s/2)))
    b=max(0,min(h-s,round(h*y-s/2)))
    return im.crop((a,b,a+s,b+s))
def sheet(images,p,size,cols):
    out=Image.new('RGB',(cols*size,((len(images)+cols-1)//cols)*(size+24)),'#072941')
    for j,(label,im) in enumerate(images):
        x=j%cols*size
        y=j//cols*(size+24)
        im.thumbnail((size,size))
        out.paste(im,(x,y))
        ImageDraw.Draw(out).text((x+4,y+size),label,font=ImageFont.truetype('arial.ttf',18),fill='white')
    out.save(p,quality=95)
if __name__=='__main__':
    rows=json.loads((C/'sources.json').read_text('utf8'))
    for n in range(0,len(rows),100):
        ims=[(str(i),ImageOps.exif_transpose(Image.open(source(i)))) for i in range(n,n+100) if source(i)]
        if ims:sheet(ims,C/f'view{n}.jpg',215,5)
