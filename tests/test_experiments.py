"""Tests hors ligne de la phase 5. Aucun chargement du modèle de diffusion."""
from pathlib import Path
import hashlib,csv,json,statistics,math
import numpy as np
import yaml,torch
from PIL import Image
from safetensors import safe_open
hub=Path('outputs/experiments')
def js(p):return json.loads(p.read_text('utf8'))
def csvrows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def test_series():
    ref=yaml.safe_load(Path('config/e1.yaml').read_text())
    original=js(Path('outputs/E1/training.json'))
    base=js(Path('outputs/baseline/results.json'))
    assert len(base)==12
    summary=js(hub/'results.json')
    assert len(summary)==len(csvrows(hub/'results.csv'))==6
    assert len(js(hub/'par_image.json'))==84 and len(js(hub/'par_prompt.json'))==42
    assert len(js(hub/'nouveaux.json'))==12
    saved=np.load(hub/'features.npz')
    vectors=dict(zip(saved['paths'],saved['features']))
    assert len(vectors)==136
    for split,n in [('train',32),('test',8)]:
        assert len([p for p in vectors if p.startswith('data/'+split+'/')])==n
    previous=None
    for i in range(1,7):
        name=f'E{i}'
        folder=Path('outputs')/name
        rank=4*2**((i-1)//2)
        steps=500 if i%2 else 1000
        assert yaml.safe_load(Path(f'config/e{i}.yaml').read_text())==dict(ref,rank=rank,alpha=rank,updates=steps)
        meta=js(folder/'training.json')
        assert meta['base_verified'] and meta['base_sha256']==original['base_sha256'] and meta['key']==original['key']
        assert meta['trainable']==797184*rank//4 and meta['steps']==steps
        metrics=csvrows(folder/'training_metrics.csv')
        assert [int(x['step']) for x in metrics]==list(range(1,steps+1))
        assert all(math.isfinite(float(x['loss'])) and float(x['lr'])==.0001 and float(x['seconds'])>0 for x in metrics)
        if not i%2:assert previous==metrics[:500]
        previous=metrics
        series=folder if i in (1,2,4,6) else Path('outputs')/f'E{i+1}'
        if i%2:
            probe=js(series/'probe.json')
            assert probe['delta']>0 and probe['stable'] and probe['base_verified']
        for step in range(100 if i%2 else 600,steps+1,100):
            state=torch.load(series/f'checkpoint-{step:04}.pt',weights_only=True,map_location='cpu')
            assert len(state['history'])==step and state['rng'] and state['scaler'] and state['generator'].numel()>0
            assert len(state['optimizer']['state'])==256 and all(int(v['step'])==step for v in state['optimizer']['state'].values())
        weights=Path('models/lora')/name/'pytorch_lora_weights.safetensors'
        digest=sha(weights)
        assert weights.stat().st_size==meta['weight_bytes']
        with safe_open(str(weights),framework='np') as f:
            assert all(k.startswith('unet.') and 'lora' in k.lower() for k in f.keys())
            assert sorted(hashlib.sha256(f.get_tensor(k).tobytes()).hexdigest() for k in f.keys())==sorted(hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in state['adapter'].values())
        rows=js(folder/'results.json')
        assert len(rows)==len({r['sha256'] for r in rows})==12
        assert js(folder/'scheduler/scheduler_config.json')==js(Path('outputs/baseline/scheduler/scheduler_config.json'))
        for r in rows+[js(folder/f'new_{j}.json') for j in (1,2)]:
            p=Path(r['path'])
            assert p.parent==folder and sha(p)==r['sha256'] and r['weights_sha256']==digest and r['adapters']==[name]
            with Image.open(p) as im:
                assert im.size==(512,512) and im.mode=='RGB'
                im.verify()
            refrow=js(Path('outputs/baseline' if r['prompt_id']<=6 else 'outputs/E1')/p.with_suffix('.json').name)
            assert all(r[k]==refrow[k] for k in ('revision','seed','prompt','negative_prompt','num_inference_steps','guidance_scale','scheduler','dtype','offload','width','height'))
            assert r['lora_scale']==1 and r['seconds']>0 and r['peak_allocated_bytes']>0
        row=summary[i-1]
        assert row['experiment']==name and row['steps']==steps and row['rank']==rank
        assert row['clip_mean']==statistics.mean(r['clip_score'] for r in rows)
        assert all(math.isfinite(v) for v in row.values() if isinstance(v,float))
        assert abs(row['training_s']-sum(float(h['seconds']) for h in metrics))<1e-5
        assert 0<=row['diversity']<=2 and 0<row['train_mean']<=row['train_max']<=1
        print(name,'OK')
    for stem in ['loss','clip','rang','etapes','cout','tailles','similarite']:
        Image.open(hub/(stem+'.png')).verify()
    for stem in ['galerie','generalisation','test','voisins_1','voisins_2','voisins_3']:
        Image.open(hub/(stem+'.jpg')).verify()
if __name__=='__main__':test_series()
