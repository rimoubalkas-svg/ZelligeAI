import csv,json,hashlib,math,statistics
from pathlib import Path
from datetime import datetime
from PIL import Image
import yaml
out=Path('outputs/baseline')
cfg=yaml.safe_load(Path('config/baseline.yaml').read_text('utf8'))
rows=json.loads((out/'results.json').read_text('utf8'))
table=list(csv.DictReader((out/'results.csv').open(encoding='utf-8-sig')))
assert len(rows)==len(table)==len(list(out.glob('*.png')))==12
assert len(set(r['sha256'] for r in rows))==12
assert {(r['prompt_id'],r['seed']) for r in rows}=={(i,s) for i in range(1,7) for s in [42,123]}
assert json.loads((out/'scheduler/scheduler_config.json').read_text())['_class_name']==cfg['scheduler']
for r,c in zip(rows,table):
    assert all(str(v)==c[k] for k,v in r.items())
    assert not r['adapters'] and r['lora_scale']==r['adapter_layers']==0
    assert cfg['prompts'][r['prompt_id']-1]==r['prompt']
    assert all(r[k]==v for k,v in cfg.items() if k not in ('prompts','seeds'))
    p=Path(r['path'])
    assert p==out/f"p{r['prompt_id']:02}_s{r['seed']}.png"
    measured=json.loads(p.with_suffix('.json').read_text('utf8'))
    assert all(r[k]==v for k,v in measured.items() if k!='clip_score')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    with Image.open(p) as im:
        im.load()
        assert im.size==(512,512) and im.mode=='RGB' and im.convert('L').getextrema()[0]<im.convert('L').getextrema()[1]
    assert datetime.fromisoformat(r['started_utc']).tzinfo
    assert math.isfinite(r['seconds']) and r['seconds']>0
    assert 0<r['peak_allocated_bytes']<=r['peak_reserved_bytes']
    assert 0<r['clip_score']<=100
Image.open(out/'galerie.jpg').verify()
print('12 PNG, 12 mesures, paramètres, empreintes et absence de LoRA vérifiés')
for r in sorted(rows,key=lambda r:(r['prompt_id'],r['seed'])):
    print(r['prompt_id'],r['seed'],round(r['seconds'],3),round(r['clip_score'],3))
for k in ['seconds','peak_allocated_bytes','peak_reserved_bytes','clip_score']:
    x=[r[k] for r in rows]
    print(k,sum(x),statistics.mean(x),statistics.median(x),max(x))
