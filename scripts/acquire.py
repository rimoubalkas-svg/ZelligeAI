from collect import *
from PIL import ImageOps
rows=json.loads((C/'sources.json').read_text('utf8'))
ids=list(map(int,'2 5 8 17 32 33 34 35 62 64 89 91 95 109 113 114 125 126 128 130 133 141 151 157 158 160 162 164 175 187 202 221 232 233 234 236 237 239 240 241 243 244 247 249 251 253 255 18 40 123 129 159 168 174 181 217 228 245 242 156'.split()))
if sys.argv[1]=='preview':
    urls={}
    for k in range(0,len(ids),50):
        batch=ids[k:k+50]
        data=api(pageids='|'.join(str(rows[i]['id']) for i in batch),prop='imageinfo',iiprop='url|size',iiurlwidth=1280)['pages']
        for i in batch:
            a=data[str(rows[i]['id'])]['imageinfo'][0]
            rows[i]['dimensions']=[a['width'],a['height']]
            if '/thumb/' in a.get('thumburl',''):urls[i]=a['thumburl']
    (C/'sources.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),'utf8')
    (C/'preview.json').write_text(json.dumps(urls),'utf8')
else:
    ids=[int(s.split()[0]) for s in Path('config/captions.txt').read_text('utf8').splitlines() if s.strip()]
    urls={i:rows[i]['url'] for i in ids}
limited=0
for i,url in urls.items():
    f=C/f'large{i}.jpg' if sys.argv[1]=='preview' else D/'raw'/f'{i}.jpg'
    if f.exists():continue
    try:
        time.sleep(1.5 if sys.argv[1]=='preview' else 65)
        while True:
            r=requests.get(url,headers={'User-Agent':'ZelligeAI/0.2 (EMSI academic dataset; Python requests)'},timeout=90)
            if r.status_code!=429:break
            delay=int(r.headers.get('retry-after',600))
            limited+=1
            print(i,'pause',delay,r.headers.get('Date'),r.headers.get('Age'),flush=True)
            if limited>=4:sys.exit(2)
            time.sleep(max(delay+5,75*limited))
        limited=0
        r.raise_for_status()
        Image.open(BytesIO(r.content)).verify()
        im=ImageOps.exif_transpose(Image.open(BytesIO(r.content)))
        im.load()
        f.write_bytes(r.content)
        print(i,im.size,flush=True)
    except Exception as e:print(i,str(e)[:50],flush=True)
