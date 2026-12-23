import sys,os
from pathlib import Path
sys.path.insert(0,str(Path('scripts').resolve()))
os.environ['HF_HOME']=str(Path('.cache/hf').resolve())
os.environ['HF_DATASETS_CACHE']=str(Path('.cache/hf/datasets').resolve())
os.environ['HF_HUB_OFFLINE']='1'
from dataset import *
from datasets import load_dataset
from diffusers.image_processor import VaeImageProcessor

rows=list(csv.DictReader((D/'metadata.csv').open(encoding='utf-8-sig')))
assert len(rows)==40
for k in ('sha256','png_sha256','url','page','file_name','text'):
    assert len({r[k] for r in rows})==40
seen=[]
for split,n in [('train',32),('test',8)]:
    directory=D/split
    selected={r['file_name']:r for r in rows if r['split']==split}
    assert len(selected)==n and set(selected)=={p.name for p in directory.glob('*.png')}
    loaded=load_dataset('imagefolder',data_files={split:[str(directory/'*.png'),str(directory/'metadata.jsonl')]},split=split,download_mode='force_redownload')
    assert len(loaded)==n and set(loaded['text'])=={r['text'] for r in selected.values()}
    processor=VaeImageProcessor()
    for item in loaded:
        assert item['image'].size==(512,512)
        tensor=processor.preprocess(item['image'])
        assert tuple(tensor.shape)==(1,3,512,512)
    for line in (directory/'metadata.jsonl').read_text('utf8').splitlines():
        obj=json.loads(line)
        r=selected[obj['file_name']]
        assert r['text']==obj['text'] and r['text'].startswith('zellige_moroccan,')
        assert r['author'].strip() and r['url'].startswith('https://upload.wikimedia.org/') and r['page'].startswith('https://commons.wikimedia.org/')
        slug=r['license'].split()
        assert r['license_url'].rstrip('/').endswith('creativecommons.org/licenses/'+slug[1].lower()+'/'+slug[2])
        raw=D/'raw'/r['raw_file']
        assert digest(raw)==r['sha256']
        with Image.open(raw) as im:im.verify()
        p=directory/r['file_name']
        assert digest(p)==r['png_sha256']
        with Image.open(p) as im:
            assert im.mode=='RGB' and im.size==(512,512)
            ph,sharp=features(im)
            assert ph==r['phash'] and sharp>100
            seen.append(ph)
    print(split,n,'OK',flush=True)
assert len(seen)==40 and min(distance(a,b) for a,b in itertools.combinations(seen,2))>8
print('ImageFolder, Diffusers, SHA-256, pHash, netteté, métadonnées OK')
