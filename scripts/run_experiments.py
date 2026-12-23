"""Lancement séquentiel depuis la racine, avec reprise à chaque étape validée."""
import os,sys,subprocess,json,yaml
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
hub=Path('outputs/experiments')
hub.mkdir(parents=True,exist_ok=True)
def run(*args):
    subprocess.run([sys.executable,'-u',*args],check=True)
def progress(**info):
    p=hub/'progress.json'
    state={}
    p.with_suffix('.tmp').write_text(json.dumps(dict(state,**info),indent=2))
    p.with_suffix('.tmp').replace(p)
ref=yaml.safe_load(Path('config/e1.yaml').read_text())
for i in range(2,7):
    rank=4*2**((i-1)//2)
    cfg=dict(ref,rank=rank,alpha=rank,updates=500 if i%2 else 1000)
    p=Path(f'config/e{i}.yaml')
    if not p.exists():p.write_text(yaml.safe_dump(cfg,sort_keys=False),'utf8')
    assert yaml.safe_load(p.read_text())==cfg
for name in ('E2','E4','E6'):
    folder=Path('outputs')/name
    if not (folder/'training.json').exists():
        run('scripts/train_lora.py','--series',name)
    assert json.loads((folder/'training.json').read_text())['steps']==1000
for i in range(2,7):
    exp=f'E{i}'
    progress(stage='generation',experiment=exp,rank=4*2**((i-1)//2),step=500 if i%2 else 1000)
    if not all((Path('outputs')/exp/(stem+suffix)).exists() for stem in
               [f'p{j:02}_s{s}' for j in range(1,7) for s in (42,123)]+['new_1','new_2'] for suffix in ('.png','.json')):
        run('scripts/evaluate_lora.py','--generate','--experiment',exp)
    if not (Path('outputs')/exp/'results.json').exists():
        run('scripts/score_baseline.py','--experiment',exp)
progress(stage='analysis')
run('scripts/compare_experiments.py',*(['--cached'] if '--cached' in sys.argv else []))
run('tests/test_experiments.py')
summary=json.loads((hub/'results.json').read_text())
progress(stage='verified',completed=[r['experiment'] for r in summary],remaining_seconds=0,
         additional_updates=2500,reference_pairs=72,novel_images=12,training=summary)
