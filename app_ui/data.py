import os,json,csv,uuid
from pathlib import Path
from datetime import datetime
import yaml

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/app'
for key,sub in {'HF_HOME':'hf','HF_HUB_CACHE':'hf/hub','TORCH_HOME':'torch','TEMP':'tmp','TMP':'tmp','CUDA_CACHE_PATH':'cuda','XDG_CACHE_HOME':''}.items():
    os.environ[key]=str(ROOT/'.cache'/sub)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1')
def config(name):
    return yaml.safe_load((ROOT/'config'/f'{name}.yaml').read_text('utf8'))
CFG=config('selected_model')
BASE=config('baseline')
MODELS={'E1':'E1 · recommandé','E3':'E3 · alternatif','baseline':'Stable Diffusion original'}
STYLES={'Bleu et blanc':'blue and white','Turquoise':'turquoise tiles','Vert émeraude':'emerald green','Multicolore':'multicolored tiles','Motifs étoilés':'geometric star patterns','Architecture marocaine':'traditional Moroccan architecture'}
LABELS=['Étoiles bleues et blanches','Vert émeraude','Étoiles multicolores','Cour marocaine','Turquoise et or','Entrelacs et symétrie']
def table(path):
    with (ROOT/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def reference(model,i,seed):
    rows=json.loads((ROOT/'outputs'/model/'results.json').read_text('utf8'))
    return next(r for r in rows if r['prompt_id']==i and r['seed']==seed)
def archive(im,params):
    OUT.mkdir(exist_ok=True,parents=True)
    now=datetime.now().astimezone()
    stem=now.strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:6]
    png=OUT/(stem+'.png')
    im.save(png,format='PNG')
    row=dict(params,date=now.isoformat(),path=png.relative_to(ROOT).as_posix())
    temp=png.with_suffix('.tmp')
    temp.write_text(json.dumps(row,ensure_ascii=False,indent=2),'utf8')
    temp.replace(png.with_suffix('.json'))
    return row
def history():
    for p in sorted(OUT.glob('*.json'),reverse=True):
        try:
            r=json.loads(p.read_text('utf8'))
            if (ROOT/r['path']).resolve()==p.with_suffix('.png').resolve() and p.with_suffix('.png').is_file() and all(k in r for k in ('date','model','seed','prompt','seconds','lora_scale')):yield r
        except (OSError,ValueError,KeyError,TypeError):continue
