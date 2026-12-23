"""Vérifications d’E1, à exécuter depuis la racine du projet."""
import csv,hashlib,json,math,sys
from pathlib import Path
from PIL import Image
from safetensors import safe_open
import numpy as np
import yaml
out=Path('outputs/E1')
def obj(p):return p.read_text(encoding='utf8')
def load(p):return json.loads(obj(p))
def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test_train():
    cfg=yaml.safe_load(obj(Path('config/e1.yaml')))
    assert cfg['rank']==cfg['alpha']==4 and cfg['accumulation']==4 and cfg['updates']==500
    rows=[json.loads(s) for s in obj(Path('data/train/metadata.jsonl')).splitlines()]
    key=hashlib.sha256(json.dumps([cfg,rows],sort_keys=True).encode())
    assert len(rows)==32
    for r in rows:
        p=Path('data/train')/r['file_name']
        assert p.resolve().parent==Path('data/train').resolve()
        key.update(p.read_bytes())
    probe=load(out/'probe.json')
    assert probe['delta']>0 and probe['stable'] and probe['base_verified'] and probe['key']==key.hexdigest()
    hist=table(out/'training_metrics.csv')
    assert [int(h['step']) for h in hist]==list(range(1,len(hist)+1))
    assert all(all(math.isfinite(float(v)) for v in h.values()) and float(h['seconds'])>0 and float(h['loss'])>=0 and float(h['lr'])==.0001 for h in hist)
    if '--probe' in sys.argv:return
    meta=load(out/'training.json')
    assert len(hist)==meta['steps']==500 and meta['base_verified']
    assert meta['base_sha256']==probe['base_sha256'] and meta['key']==probe['key']
    assert abs(sum(float(h['seconds']) for h in hist)-meta['seconds'])<1e-4
    assert max(int(h['peak_bytes']) for h in hist)==meta['peak_bytes']
    import torch
    for step in (5,100,200,300,400,500):
        state=torch.load(out/f'checkpoint-{step:04}.pt',map_location='cpu',weights_only=True)
        assert len(state['history'])==step and state['optimizer']['state'] and state['scaler']
        assert all(int(v['step'])==step for v in state['optimizer']['state'].values())
        assert state['stats']['key']==meta['key']
    p=Path('models/lora/E1/pytorch_lora_weights.safetensors')
    assert p.stat().st_size==meta['weight_bytes']
    with safe_open(str(p),framework='np') as weights:
        tensors=[weights.get_tensor(k) for k in weights.keys()]
        assert all(k.startswith('unet.') and 'lora' in k.lower() for k in weights.keys())
        assert sum(x.size for x in tensors)==meta['trainable']==797184
        assert all(4 in x.shape and np.isfinite(x).all() for x in tensors)
        assert all(any(np.array_equal(x,v.numpy()) for v in state['adapter'].values() if x.shape==tuple(v.shape)) for x in tensors)

def test_results():
    rows=load(out/'results.json')
    assert len(rows)==len(table(out/'results.csv'))==len(table(out/'comparaison.csv'))==12
    assert len({r['sha256'] for r in rows})==12
    baseline=load(Path('outputs/baseline/results.json'))
    def idx(r):return r['prompt_id'],r['seed']
    assert sorted(map(idx,rows))==sorted(map(idx,baseline))
    for a,b in zip(sorted(baseline,key=idx),sorted(rows,key=idx)):
        assert all(a[k]==b[k] for k in ['model','revision','scheduler','dtype','width','height','batch_size','num_inference_steps','guidance_scale','negative_prompt','prompt','offload'])
        assert b['lora_scale']==1 and 0<b['clip_score']<=100
    extra=[load(p) for p in [*out.glob('scale_*.json'),*out.glob('new_*.json')]]
    assert len(extra)==5
    for r in rows+extra:
        p=Path(r['path'])
        assert sha(p)==r['sha256'] and r['seconds']>0 and r['peak_allocated_bytes']>0
        assert r['weights_sha256']==sha(Path('models/lora/E1/pytorch_lora_weights.safetensors'))
        assert r['adapters']==['E1'] and r['adapter_layers']>0
        with Image.open(p) as im:
            im.load()
            assert im.size==(512,512) and im.mode=='RGB'
    for scale in (0.,.5,1.5):
        r=load(out/f'scale_{scale:.1f}.json')
        assert r['lora_scale']==scale and r['seed']==42 and r['prompt_id']==1
    assert len({sha(p) for p in [out/'p01_s42.png',*out.glob('scale_*.png')]})==4
    assert len(table(out/'similarity.csv'))==24
    for name in ['comparaison_avant_apres.jpg','loss.png','clip.png','intensite_lora.jpg','nouveaux.jpg','voisins.jpg']:
        Image.open(out/name).verify()
    x=np.asarray(Image.open('outputs/baseline/p01_s42.png'),float)
    y=np.asarray(Image.open(out/'scale_0.0.png'),float)
    assert np.abs(x-y).mean()==load(out/'summary.json')['zero_mae']
if __name__=='__main__':
    test_train()
    if '--probe' not in sys.argv and '--train' not in sys.argv:test_results()
    print('Contrôles réussis',sys.argv[1:] or ['E1 complet'])
