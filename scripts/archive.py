"""Conserver séparément les originaux Commons, sans modifier les PNG validés."""
import csv,hashlib
from collect import *

meta=json.loads((C/'commons_metadata.json').read_text('utf8'))
rows=list(csv.DictReader((D/'metadata.csv').open(encoding='utf-8-sig')))
out=D/'originaux.csv'
def info(row):
    return meta[row['id']]['imageinfo'][0]
def path(row):
    return D/'raw'/(row['index']+'.jpg')
def report():
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','original','sha1_commons','sha256_local','url'])
        for row in rows:
            p=path(row)
            b=p.read_bytes() if p.exists() else None
            if b:
                assert hashlib.sha1(b).hexdigest()==info(row)['sha1']
                im=Image.open(BytesIO(b))
                assert list(im.size)==json.loads(row['dimensions'])
                im.load()
            w.writerow([row['index'],p.name if b else '',info(row)['sha1'],hashlib.sha256(b).hexdigest() if b else '',row['url']])
    print(sum(path(r).exists() for r in rows),'originaux',flush=True)
report()
if 'fetch' not in sys.argv:sys.exit()
pause=20
for row in sorted(rows,key=lambda r:info(r)['size']):
    if path(row).exists():continue
    time.sleep(pause)
    try:
        res=requests.get(row['url'],headers={'User-Agent':'ZelligeAI/0.2 (EMSI academic dataset; Python requests)'},timeout=100)
        if res.status_code==429:
            pause=max(90,int(res.headers.get('Retry-After',600))+5)
            print(row['index'],'pause',pause,flush=True)
            continue
        res.raise_for_status()
        assert hashlib.sha1(res.content).hexdigest()==info(row)['sha1']
        Image.open(BytesIO(res.content)).load()
        path(row).write_bytes(res.content)
        print(row['index'],'OK',flush=True)
        pause=30
    except requests.RequestException as e:print(row['index'],type(e).__name__,flush=True)
report()
