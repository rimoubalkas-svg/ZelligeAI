"""Régénération appariée, sans accès réseau ni écriture dans la référence."""
import os,json,hashlib,time,sys,subprocess
from pathlib import Path
from datetime import datetime,timezone
import yaml
os.environ['HF_HUB_OFFLINE']='1'
exp=sys.argv[sys.argv.index('--experiment')+1] if '--experiment' in sys.argv else 'E1'
out=Path('outputs')/exp
cfg=yaml.safe_load(Path('config/baseline.yaml').read_text('utf8'))
training=json.loads((out/'training.json').read_text())
assert training['steps']==yaml.safe_load(Path('config',exp.lower()+'.yaml').read_text())['updates'] and training['base_verified']
weights=Path('models/lora')/exp/'pytorch_lora_weights.safetensors'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
digest=sha(weights)
def generate():
    import torch,diffusers,transformers
    from diffusers import StableDiffusionPipeline
    from peft.tuners.tuners_utils import BaseTunerLayer
    pipe=StableDiffusionPipeline.from_pretrained('models/sd15',torch_dtype=torch.float16,variant='fp16',
        local_files_only=True,use_safetensors=True,low_cpu_mem_usage=True)
    pipe.load_lora_weights(str(weights.parent),weight_name=weights.name,adapter_name=exp,local_files_only=True)
    assert pipe.get_list_adapters().get('unet')==[exp]
    layers=sum(isinstance(m,BaseTunerLayer) for m in pipe.unet.modules())
    assert layers and not any(isinstance(m,BaseTunerLayer) for m in pipe.text_encoder.modules())
    assert type(pipe.scheduler).__name__==cfg['scheduler']
    pipe.scheduler.save_config(out/'scheduler')
    assert json.loads((out/'scheduler/scheduler_config.json').read_text())==json.loads(Path('outputs/baseline/scheduler/scheduler_config.json').read_text())
    pipe.enable_model_cpu_offload()
    pipe.enable_vae_slicing()
    pipe.set_progress_bar_config(disable=True)
    params={k:cfg[k] for k in ['width','height','num_inference_steps','guidance_scale','negative_prompt']}
    common={k:v for k,v in cfg.items() if k not in ['prompts','seeds']}
    common.update(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),diffusers=diffusers.__version__,
        transformers=transformers.__version__,offload='model',adapter_layers=layers,adapters=[exp],clip_score=None,weights_sha256=digest)
    cold=True
    def run(name,i,prompt,seed,scale):
        nonlocal cold
        p=out/(name+'.png')
        record=p.with_suffix('.json')
        if record.exists():
            row=json.loads(record.read_text('utf8'))
            assert row['weights_sha256']==digest and row['sha256']==sha(p) and row['prompt']==prompt and row['lora_scale']==scale
            return
        for module in pipe.unet.modules():
            if isinstance(module,BaseTunerLayer):
                module.set_scale(exp,scale)
                assert module.scaling[exp]==scale
        generator=torch.Generator(device='cpu').manual_seed(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stamp=datetime.now(timezone.utc).isoformat()
        t=time.perf_counter()
        with torch.inference_mode():
            result=pipe(prompt=prompt,generator=generator,num_images_per_prompt=1,**params)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-t
        assert not result.nsfw_content_detected[0]
        result.images[0].save(p)
        row=dict(common,prompt_id=i,prompt=prompt,seed=seed,lora_scale=scale,started_utc=stamp,seconds=seconds,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            path=p.as_posix(),sha256=sha(p))
        row['cold']=cold
        cold=False
        record.write_text(json.dumps(row,ensure_ascii=False,indent=2),'utf8')
        if exp!='E1':
            progress=Path('outputs/experiments/progress.json')
            done=len(list(out.glob('p??_s*.json')))+len(list(out.glob('new_*.json')))
            last=(out/'training_metrics.csv').read_text().splitlines()[-1].split(',')
            info=dict(stage='generation',experiment=exp,rank=training['rank'],step=training['steps'],
                      total=training['steps'],generated=done,planned=14,loss=float(last[1]),
                      elapsed_seconds=training['seconds'],remaining_seconds=(14-done)*seconds,
                      peak_bytes=training['peak_bytes'],trainable=training['trainable'],
                      adapter_tensor_bytes=training['trainable']*4,weight_bytes=training['weight_bytes'])
            progress.with_suffix('.tmp').write_text(json.dumps(info,indent=2))
            progress.with_suffix('.tmp').replace(progress)
        print(name,round(seconds,2),flush=True)
    for i,prompt in enumerate(cfg['prompts'],1):
        for seed in cfg['seeds']:run(f'p{i:02}_s{seed}',i,prompt,seed,1.)
    if exp=='E1':
        for s in [0.,.5,1.5]:run(f'scale_{s:.1f}',1,cfg['prompts'][0],42,s)
    for i,prompt in enumerate(['A Moroccan zellige fountain in a garden, cobalt and ochre star tessellation, afternoon light.',
        'A narrow terracotta and ivory Moroccan zellige frieze with repeating diamonds on a lime plaster wall.'],1):
        run(f'new_{i}',6+i,prompt,42,1.)
if __name__=='__main__':
    if '--generate' in sys.argv:generate()
    else:
        for args in [['scripts/evaluate_lora.py','--generate'],['scripts/score_baseline.py','--e1'],['scripts/compare_e1.py']]:
            subprocess.run([sys.executable,*args],check=True)
