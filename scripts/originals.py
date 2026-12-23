from collect import *
from PIL import ImageOps
rows=json.loads((C/'sources.json').read_text('utf8'))
def fetch(i):
    a=rows[i]
    p=D/'raw'/a['url'].split('/')[-1].split('.')[-1].lower()
    p=p.with_name(f"{i}.{p.name}")
    try:
        b=p.read_bytes() if p.exists() else get(a['url']).content
        Image.open(BytesIO(b)).verify()
        im=ImageOps.exif_transpose(Image.open(BytesIO(b))).convert('RGB')
        im.load()
        if not p.exists():p.write_bytes(b)
        im.thumbnail((380,380))
        im.save(C/f'o{i}.jpg',quality=93)
        print(i,a['license'],a['title'][:60].encode('ascii','replace'),flush=True)
    except Exception as e:print(i,str(e)[:70],flush=True)
with ThreadPoolExecutor(2) as pool:list(pool.map(fetch,map(int,sys.argv[1:])))
