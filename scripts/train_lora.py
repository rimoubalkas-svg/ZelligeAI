import os,sys,time,json,csv,hashlib,gc,random
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import yaml,torch,numpy as np
from PIL import Image
from accelerate import Accelerator
from accelerate.utils import set_seed,GradScalerKwargs
from diffusers import AutoencoderKL,UNet2DConditionModel,DDPMScheduler,StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from transformers import CLIPTokenizer,CLIPTextModel
from peft import LoraConfig,get_peft_model_state_dict,set_peft_model_state_dict

exp=sys.argv[sys.argv.index('--series')+1] if '--series' in sys.argv else 'E1'
series=exp!='E1'
ref=yaml.safe_load(Path('config/e1.yaml').read_text())
c=yaml.safe_load(Path('config',exp.lower()+'.yaml').read_text())
base=Path(c['model'])
out=Path('outputs')/exp
dest=Path('models/lora')/exp
hub=Path('outputs/experiments')
hub.mkdir(exist_ok=True,parents=True)
for d in (out,dest):d.mkdir(parents=True,exist_ok=True)
acc=Accelerator(mixed_precision=c['precision'],gradient_accumulation_steps=c['accumulation'],
    kwargs_handlers=[GradScalerKwargs(init_scale=c['initial_scale'])])
assert acc.num_processes==1 and acc.device.type=='cuda'
device=acc.device
set_seed(c['seed'])
opts=dict(local_files_only=True,variant='fp16',use_safetensors=True)
def write(p,data):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False),'utf8')
    temp.replace(p)
def clear():
    gc.collect()
    torch.cuda.empty_cache()
def fingerprint(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if 'lora_' not in name:
            assert not p.requires_grad
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def count(m):return sum(p.numel() for p in m.parameters())
data=Path('data/train')
rows=[json.loads(line) for line in (data/'metadata.jsonl').read_text('utf8').splitlines()]
assert len(rows)==32 and len({r['file_name'] for r in rows})==32
key=hashlib.sha256(json.dumps([ref,rows],sort_keys=True).encode())
for r in rows:
    p=data/r['file_name']
    assert p.resolve().parent==data.resolve() and r['text']
    key.update(p.read_bytes())
key=key.hexdigest()
cache=Path('outputs/E1/features.pt')
if series:assert cache.exists()
@torch.no_grad()
def features():
    if cache.exists():
        saved=torch.load(cache,map_location='cpu',weights_only=True)
        assert saved['key']==key
        return saved
    vae=AutoencoderKL.from_pretrained(base/'vae',torch_dtype=torch.float16,**opts).requires_grad_(False).eval().to(device)
    n=count(vae)
    lat=[]
    gen=torch.Generator(device=device).manual_seed(c['seed'])
    for r in rows:
        im=Image.open(data/r['file_name']).convert('RGB')
        assert im.size==(512,512)
        x=torch.from_numpy(np.array(im)).permute(2,0,1)[None].to(device).float()/127.5-1
        lat.append((vae.encode(x.half()).latent_dist.sample(generator=gen)*vae.config.scaling_factor).cpu())
    del vae
    clear()
    print('Latents prêts',flush=True)
    tok=CLIPTokenizer.from_pretrained(base/'tokenizer',local_files_only=True)
    enc=CLIPTextModel.from_pretrained(base/'text_encoder',dtype=torch.float16,**opts).requires_grad_(False).eval().to(device)
    n+=count(enc)
    embeds=[]
    for r in rows:
        ids=tok(r['text'],padding='max_length',max_length=tok.model_max_length,truncation=True,return_tensors='pt').input_ids
        embeds.append(enc(ids.to(device))[0].cpu())
    saved=dict(key=key,z=torch.cat(lat),e=torch.cat(embeds),frozen=n)
    assert all(torch.isfinite(saved[k]).all() for k in ('z','e'))
    torch.save(saved,cache)
    return saved
print(torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
started=time.perf_counter()
f=features()
clear()
print('Features',f['z'].shape,f['e'].shape,flush=True)
set_seed(c['seed'])
net=UNet2DConditionModel.from_pretrained(base/'unet',torch_dtype=torch.float16,**opts).requires_grad_(False)
net.add_adapter(LoraConfig(r=c['rank'],lora_alpha=c['alpha'],target_modules=c['targets'],init_lora_weights=c['init_lora_weights'],lora_dropout=0.))
params=[]
for name,p in net.named_parameters():
    assert p.requires_grad==('lora_' in name)
    if p.requires_grad:
        p.data=p.data.float()
        params.append(p)
net.enable_gradient_checkpointing()
net.train()
initial=fingerprint(net)
net.to(device)
opt=acc.prepare_optimizer(torch.optim.AdamW(params,lr=c['learning_rate'],betas=tuple(c['betas']),eps=c['epsilon'],weight_decay=c['weight_decay']))
noise=DDPMScheduler.from_pretrained(base/'scheduler',local_files_only=True)
assert noise.config.prediction_type=='epsilon'
n=sum(p.numel() for p in params)
stats=dict(gpu=torch.cuda.get_device_name(),key=key,base_sha256=initial,trainable=n,unet=count(net),total=count(net)+f['frozen'],percent=100*n/(count(net)+f['frozen']))
if series:
    orig=json.loads(Path('outputs/E1/training.json').read_text())
    assert orig['base_sha256']==initial and orig['key']==key
print(stats,flush=True)
rng=random.Random(c['seed'])
g=torch.Generator(device=device).manual_seed(c['seed'])
queue=[]
hist=[]
def adapter():return {k:t.detach().cpu().clone() for k,t in get_peft_model_state_dict(net).items()}
def checkpoint(step):
    tmp=out/'resume.tmp'
    torch.save(dict(stats=stats,history=hist,queue=queue,rng=rng.getstate(),generator=g.get_state(),scaler=acc.scaler.state_dict(),optimizer=opt.state_dict(),adapter=adapter()),tmp)
    tmp.replace(out/(f'checkpoint-{step:04}.pt' if step%100==0 or step==5 else 'latest.pt'))
def log():
    with (out/'training_metrics.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=hist[0].keys())
        w.writeheader()
        w.writerows(hist)
files=sorted(out.glob('checkpoint-*.pt'))
if series and (out/'latest.pt').exists():
    files.append(out/'latest.pt')
    files.sort(key=lambda p:p.stat().st_mtime_ns)
if exp=='E2':files.insert(0,Path('outputs/E1/checkpoint-0500.pt'))
if files:
    for candidate in reversed(files):
        try:
            state=torch.load(candidate,map_location='cpu',weights_only=True)
            assert state['stats']['trainable']==n and state['stats']['key']==key
            assert len(state['adapter'])==len(state['optimizer']['state'])==len(params)
            assert all(torch.isfinite(v).all() for v in state['adapter'].values())
            assert all(int(v['step'])==len(state['history']) for v in state['optimizer']['state'].values())
            assert state['generator'].numel()>0 and state['scaler'] and state['rng']
            break
        except Exception as error:
            print('Checkpoint inutilisable',candidate,error,flush=True)
    else:raise RuntimeError('Aucun checkpoint valide')
    assert state['stats']['key']==key and state['stats']['base_sha256']==initial
    set_peft_model_state_dict(net,state['adapter'])
    opt.load_state_dict(state['optimizer'])
    acc.scaler.load_state_dict(state['scaler'])
    g.set_state(state['generator'])
    rng.setstate(state['rng'])
    queue,hist=state['queue'],state['history']
    assert all(torch.equal(v,state['adapter'][k]) for k,v in adapter().items())
    assert all(int(v['step'])==len(hist) for v in opt.state_dict()['state'].values())
    assert opt.param_groups[0]['lr']==c['learning_rate'] and state['stats']['trainable']==n
    assert torch.equal(g.get_state(),state['generator']) and rng.getstate()==state['rng']
    print('Reprise vérifiée',candidate,len(hist),flush=True)
    del state
    log()
before=adapter()
clear()
torch.cuda.synchronize()
print('Prêt',time.perf_counter()-started,torch.cuda.mem_get_info(),flush=True)
skips=0
def export(name):
    folder=Path('models/lora')/name
    target=Path('outputs')/name
    target.mkdir(parents=True,exist_ok=True)
    folder.mkdir(parents=True,exist_ok=True)
    assert fingerprint(net)==initial
    weights=convert_state_dict_to_diffusers(adapter())
    assert all(torch.isfinite(v).all() for v in weights.values())
    StableDiffusionPipeline.save_lora_weights(str(folder),unet_lora_layers=weights,safe_serialization=True)
    if target!=out:
        import shutil
        shutil.copyfile(out/'training_metrics.csv',target/'training_metrics.csv')
    write(target/'training.json',dict(stats,rank=c['rank'],steps=len(hist),seconds=sum(r['seconds'] for r in hist),
        session_seconds=time.perf_counter()-started,peak_bytes=max(r['peak_bytes'] for r in hist),base_verified=True,
        weight_bytes=(folder/'pytorch_lora_weights.safetensors').stat().st_size))
def active(step):
    return 'E'+str(int(exp[1])-1) if exp in ('E4','E6') and step<=500 else exp
if series and len(hist)==500 and exp!='E2':export(active(500))
while len(hist)<c['updates']:
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    losses=[]
    opt.zero_grad(set_to_none=True)
    for _ in range(c['accumulation']):
        if not queue:queue=rng.sample(range(32),32)
        i=queue.pop()
        z=f['z'][i:i+1].to(device)
        emb=f['e'][i:i+1].to(device)
        eps=torch.randn(z.shape,generator=g,device=device,dtype=z.dtype)
        ts=torch.randint(0,noise.config.num_train_timesteps,(1,),device=device,generator=g)
        with acc.autocast():
            pred=net(noise.add_noise(z,eps,ts),ts,emb).sample
            loss=torch.nn.functional.mse_loss(pred.float(),eps.float())
        assert torch.isfinite(loss)
        losses.append(loss.item())
        acc.backward(loss)
        del loss,pred
    norm=acc.clip_grad_norm_(params,c['clip_norm'])
    opt.step()
    torch.cuda.synchronize()
    if opt.step_was_skipped:
        skips+=1
        assert skips<12
        continue
    step=len(hist)+1
    hist.append(dict(step=step,loss=sum(losses)/len(losses),lr=opt.param_groups[0]['lr'],seconds=time.perf_counter()-t,
        peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),grad_norm=norm.item()))
    if series:
        if step!=5 and step%100:checkpoint(step)
        elapsed=sum(r['seconds'] for r in hist)
        write(hub/'progress.json',dict(stage='training',experiment=active(step),rank=c['rank'],step=step,total=1000,
            loss=hist[-1]['loss'],elapsed_seconds=elapsed,remaining_seconds=(1000-step)*float(np.median([r['seconds'] for r in hist[-50:]])),
            peak_bytes=max(r['peak_bytes'] for r in hist),trainable=n,adapter_tensor_bytes=n*4))
    log()
    if step<=5 or step%10==0:print(hist[-1],flush=True)
    if step==5:
        now=adapter()
        assert all(torch.isfinite(v).all() for v in now.values())
        delta=max((now[k]-v).abs().max().item() for k,v in before.items())
        assert delta>0 and fingerprint(net)==initial
        estimate=sum(r['seconds'] for r in hist)*c['updates']/5
        stable=max(r['peak_bytes'] for r in hist[1:])-min(r['peak_bytes'] for r in hist[1:])<128*2**20
        write(out/'probe.json',dict(stats,delta=delta,estimated_seconds=estimate,stable=stable,base_verified=True))
        checkpoint(step)
        print('Estimation',estimate,'stable',stable,flush=True)
        if series:assert stable and all(np.isfinite(r['loss']) for r in hist)
        elif (estimate>5400 or not stable) and '--colab' not in sys.argv:sys.exit(0)
    if step%100==0:checkpoint(step)
    if series and step==500:export(active(step))
if series:
    export(exp)
    sys.exit(0)
assert fingerprint(net)==initial
weights=convert_state_dict_to_diffusers(adapter())
assert all(torch.isfinite(v).all() for v in weights.values())
StableDiffusionPipeline.save_lora_weights(str(dest),unet_lora_layers=weights,safe_serialization=True)
write(out/'training.json',dict(stats,steps=len(hist),seconds=sum(r['seconds'] for r in hist),session_seconds=time.perf_counter()-started,
    peak_bytes=max(r['peak_bytes'] for r in hist),base_verified=True,weight_bytes=(dest/'pytorch_lora_weights.safetensors').stat().st_size))
