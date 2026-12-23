from review import *
import csv, hashlib, itertools, random, shutil
import numpy as np
from collections import Counter

def features(im):
    x=np.array(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),float)
    basis=np.cos(np.pi/32*np.outer(np.arange(8),np.arange(32)+.5))
    coeff=basis@x@basis.T
    ph=int.from_bytes(np.packbits(coeff>np.median(coeff)).tobytes(),'big')
    a=np.array(im.convert('L'),float)
    lap=sum(np.roll(a,k,axis=j) for j in (0,1) for k in (-1,1))-4*a
    return f'{ph:016x}',round(float(lap[1:-1,1:-1].var()),2)

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def distance(a,b):return (int(a,16)^int(b,16)).bit_count()
def specs():
    for line in Path('config/captions.txt').read_text('utf8').splitlines():
        if line.strip():
            i,x,y,z,caption=line.split(maxsplit=4)
            yield int(i),list(map(float,[x,y,z])),caption

def main():
    rows=json.loads((C/'sources.json').read_text('utf8'))
    images={}
    records=[]
    for i,box,caption in specs():
        p=source(i)
        if not p:print('Absent',i);continue
        a=rows[i].copy()
        a.pop('thumb')
        im=crop(i,box)
        if im.width<512:print('Trop petit',i,im.width);continue
        im=im.resize((512,512),Image.Resampling.LANCZOS)
        images[i]=im
        ph,blur=features(im)
        records.append(dict(index=i,file_name=f'zellige_{i:03}.png',text='zellige_moroccan, traditional Moroccan zellige tilework, '+caption,
            **a,phash=ph,sharpness=blur,sha256=digest(p),crop=box))
    sheet([(str(i),im.copy()) for i,im in images.items()],C/'crops.jpg',230,5)
    pairs=[(a['index'],b['index'],distance(a['phash'],b['phash'])) for a,b in itertools.combinations(records,2)]
    print(len(records),sorted(pairs,key=lambda x:x[2])[:5],min(r['sharpness'] for r in records))
    if 'publish' not in sys.argv:return
    assert len(images)==len(records)==40 and min(d for _,_,d in pairs)>8
    assert len({r['sha256'] for r in records})==40
    # Échantillonnage par groupes visuels indivisibles
    groups=[{32,33,34,35},{8,64,62,95},{125,126,128,157,158,202,239,243,244,245,123,242},{133,175,237,241},{162,236}]
    sets=[g&images.keys() for g in groups]
    sets+=[{i} for i in sorted(images) if not any(i in g for g in sets)]
    rng=random.Random(42)
    rng.shuffle(sets)
    test=set()
    for group in sets:
        if len(test|group)<=8:test.update(group)
    assert len(test)==8
    credits=['# Crédits Wikimedia Commons','Chaque recadrage carré redimensionné en 512 × 512 conserve la licence indiquée. Pour CC BY-SA, partager les adaptations sous cette même licence.']
    previews=json.loads((C/'preview.json').read_text())
    for split in ['train','test']:
        lines=[]
        for r in records:
            i=r['index']
            if (i in test)!=(split=='test'):continue
            r['split']=split
            p=source(i)
            r['download_url']=previews[str(i)] if p.name.startswith('large') else r['url']
            raw=D/'raw'/p.name
            if p!=raw:shutil.copyfile(p,raw)
            r['raw_file']=raw.name
            r['raw_size']=Image.open(raw).size
            target=D/split/r['file_name']
            images[i].save(target)
            r['png_sha256']=digest(target)
            lines.append(json.dumps({k:r[k] for k in ('file_name','text')},ensure_ascii=False))
            credits.append(f"- {target.name} — [{r['title']}]({r['page']}) — {r['credit'] or r['author']} — [{r['license']}]({r['license_url']}) — [fichier utilisé]({r['download_url']})")
        (D/split/'metadata.jsonl').write_text('\n'.join(lines)+'\n','utf8')
    with (D/'metadata.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (D/'ATTRIBUTIONS.md').write_text('\n\n'.join(credits),'utf8')
    sheet([(str(r['index'])+' '+r['split'],images[r['index']]) for r in records],D/'galerie.jpg',320,5)
    (D/'doublons.csv').write_text('a,b,distance_phash\n'+''.join(f'{i},{j},{d}\n' for i,j,d in sorted(pairs,key=lambda t:t[2])),'utf8')
    print(Counter(r['license'] for r in records),sorted(test))
if __name__=='__main__':main()
