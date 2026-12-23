"""Contrôle local du classement, des sources et du chargement, sans rendu."""
import csv,hashlib,json,math,os,statistics
from pathlib import Path
import yaml
from PIL import Image
root=Path(__file__).resolve().parents[1]
os.chdir(root)
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HOME']=str(root/'.cache/hf')
out=Path('outputs/evaluation')
def table(p):
    with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def read(p):return json.loads(Path(p).read_text('utf8'))
def sha(p):return Path(p).read_bytes()
cfg=yaml.safe_load(Path('config/selected_model.yaml').read_text('utf8'))
def test_data():
    entries=table(out/'comparaison_finale.csv')
    assert [r['experiment'] for r in entries]==['baseline']+[f'E{i}' for i in range(1,7)]
    assert entries[0]['new_clip']=='ND' and entries[0]['loss_finale']=='SO'
    for x in entries:
        d=Path('outputs')/x['experiment']
        rows=read(d/'results.json')
        assert len(rows)==12
        assert math.isclose(statistics.mean(r['clip_score'] for r in rows),float(x['clip_mean']))
        if d.name!='baseline':
            log=table(d/'training_metrics.csv')
            assert float(log[-1]['loss'])==float(x['loss_finale'])
            assert len(log)==int(x['steps'])
            assert math.isclose(sum(float(h['seconds']) for h in log),float(x['training_s']))
            assert int(x['trainable'])==read(d/'training.json')['trainable']
    ranks=table(out/'analyse_sensibilite.csv')
    profiles=table(out/'ponderations.csv')
    assert len(ranks)==30 and len(profiles)==5
    for weights in profiles:
        name=weights.pop('profil')
        assert sum(map(float,weights.values()))==100
        ordered=[r for r in ranks if r['profil']==name]
        assert len(ordered)==6 and [int(r['rang']) for r in ordered]==list(range(1,7))
        assert all(float(a['score'])>=float(b['score']) for a,b in zip(ordered,ordered[1:]))
        for r in ordered:
            x=next(x for x in entries if x['experiment']==r['experience'])
            total=0
            for k,w in weights.items():
                vals=[float(rec[k]) for rec in entries[1:]]
                val=float(x[k])
                if k in ['train_mean','training_without_long_steps_s','matched_warm_s','size_bytes']:
                    val=max(vals)+min(vals)-val
                total+=float(w)*(val-min(vals))/(max(vals)-min(vals))
            assert math.isclose(total,float(r['score']))
    best=table(out/'classement.csv')
    assert [cfg['experiment'],cfg['alternative']]==[r['experience'] for r in best[:2]]
    for p in ['sensibilite.png','classement.png']:Image.open(out/p).verify()
    for s in [0.,.5,1.,1.5]:
        p=Path('outputs')/cfg['experiment']/('p01_s42.json' if s==1 else f'scale_{s:.1f}.json')
        r=read(p)
        assert r['lora_scale']==s and r['seed']==42 and r['prompt_id']==1 and r['weights_sha256']==cfg['adapter_sha256']
        assert hashlib.sha256(sha(r['path'])).hexdigest()==r['sha256']
        if s==0:assert Image.open(r['path']).tobytes()==Image.open('outputs/baseline/p01_s42.png').tobytes()
def test_load():
    import torch
    from diffusers import StableDiffusionPipeline
    from peft.tuners.tuners_utils import BaseTunerLayer
    p=Path(cfg['adapter_path'])
    assert hashlib.sha256(sha(p)).hexdigest()==cfg['adapter_sha256']
    base=yaml.safe_load(Path('config/baseline.yaml').read_text())
    assert all(base[k]==v for k,v in cfg['inference'].items())
    pipe=StableDiffusionPipeline.from_pretrained(cfg['base_path'],torch_dtype=torch.float16,variant=cfg['variant'],local_files_only=True,use_safetensors=True,low_cpu_mem_usage=True)
    assert type(pipe.scheduler).__name__==cfg['inference']['scheduler']
    name=cfg['experiment']
    pipe.load_lora_weights(str(p.parent),weight_name=p.name,adapter_name=name,local_files_only=True)
    pipe.set_adapters([name],adapter_weights=[cfg['lora_scale']])
    layers=[m for m in pipe.unet.modules() if isinstance(m,BaseTunerLayer)]
    assert len(layers)==128 and all(m.r[name]==cfg['rank'] and m.scaling[name]==cfg['lora_scale'] for m in layers)
    assert not any(isinstance(m,BaseTunerLayer) for m in pipe.text_encoder.modules())
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    print(name,len(layers),'projections LoRA actives, chargement hors ligne réussi')
if __name__=='__main__':
    test_data()
    print('Données, pondérations, classements, intensités et empreintes vérifiés')
    test_load()
