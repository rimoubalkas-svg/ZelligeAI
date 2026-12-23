from collect import *
for n in range(0,len(json.loads((C/'sources.json').read_text('utf8'))),100):
    sheet=Image.new('RGB',(1100,1100),'white')
    for i in range(n,n+100):
        p=C/f'{i}.jpg'
        if not p.exists():continue
        im=Image.open(p)
        im.thumbnail((108,93))
        x,y=i%10*110,i%100//10*110
        sheet.paste(im,(x,y))
        ImageDraw.Draw(sheet).text((x,y+92),str(i),fill='black',font=ImageFont.truetype('arial.ttf',15))
    sheet.save(C/f'sheet{n}.jpg',quality=90)
