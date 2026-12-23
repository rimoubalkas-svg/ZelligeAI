"""Baseline SD 1.5 locale. Exécuter après chargement de scripts/env.ps1."""
import os, time, json, hashlib, sys
from pathlib import Path
from datetime import datetime, timezone
import yaml
root=Path(__file__).resolve().parents[1]
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HOME']=str(root/'.cache/hf')
import torch, diffusers, transformers
from diffusers import StableDiffusionPipeline
from peft.tuners.tuners_utils import BaseTunerLayer

out=root/'outputs/baseline'
out.mkdir(parents=True,exist_ok=True)
cfg=yaml.safe_load((root/'config/baseline.yaml').read_text('utf8'))
model=root/'models/sd15'
assert torch.cuda.is_available() and cfg['lora_scale']==0 and cfg['batch_size']==1
print('GPU',torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
start=time.perf_counter()
pipe=StableDiffusionPipeline.from_pretrained(str(model),torch_dtype=torch.float16,
    variant='fp16',use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True)
assert type(pipe.scheduler).__name__==cfg['scheduler']
assert pipe.safety_checker is not None
layers=sum(isinstance(m,BaseTunerLayer) for net in (pipe.unet,pipe.text_encoder) for m in net.modules())
assert not layers and not pipe.get_list_adapters()
assert not any('lora' in k.lower() for net in (pipe.unet,pipe.text_encoder) for k in net.state_dict())
assert pipe.unet.dtype==pipe.vae.dtype==pipe.text_encoder.dtype==torch.float16
mode='sequential' if '--sequential' in sys.argv else 'model'
if mode=='sequential':
    pipe.enable_sequential_cpu_offload()
    pipe.enable_vae_tiling()
    pipe.enable_attention_slicing('max')
else:
    pipe.enable_model_cpu_offload()
pipe.enable_vae_slicing()
pipe.set_progress_bar_config(disable=True)
torch.cuda.synchronize()
print('Chargé',time.perf_counter()-start,flush=True)
pipe.scheduler.save_config(out/'scheduler')
params={k:cfg[k] for k in ['width','height','num_inference_steps','guidance_scale','negative_prompt']}
common={k:v for k,v in cfg.items() if k not in ['seeds','prompts']}
common.update(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),diffusers=diffusers.__version__,
    transformers=transformers.__version__,offload=mode,adapter_layers=layers,adapters=[],clip_score=None)
for i,prompt in enumerate(cfg['prompts'],1):
    for seed in cfg['seeds']:
        name=f'p{i:02}_s{seed}'
        image=out/(name+'.png')
        record=out/(name+'.json')
        if record.exists():
            old=json.loads(record.read_text('utf8'))
            assert old['prompt']==prompt and old['seed']==seed and all(old[k]==v for k,v in common.items() if k!='offload')
            assert hashlib.sha256(image.read_bytes()).hexdigest()==old['sha256']
            continue
        generator=torch.Generator(device='cpu').manual_seed(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stamp=datetime.now(timezone.utc).isoformat()
        t=time.perf_counter()
        with torch.inference_mode():
            result=pipe(prompt=prompt,generator=generator,num_images_per_prompt=1,**params)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-t
        allocated=torch.cuda.max_memory_allocated()
        reserved=torch.cuda.max_memory_reserved()
        im=result.images[0]
        assert im.size==(512,512) and im.mode=='RGB' and not result.nsfw_content_detected[0]
        assert im.convert('L').getextrema()[0]!=im.convert('L').getextrema()[1]
        im.save(image)
        row=dict(common,prompt_id=i,prompt=prompt,seed=seed,started_utc=stamp,seconds=seconds,
                 peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,
                 path=image.relative_to(root).as_posix(),sha256=hashlib.sha256(image.read_bytes()).hexdigest())
        record.write_text(json.dumps(row,ensure_ascii=False,indent=2),'utf8')
        print(name,round(seconds,3),'s',round(allocated/2**20,1),'Mio',flush=True)
