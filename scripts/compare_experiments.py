"""Évaluation commune. Les huit vues réservées sont lues uniquement ici."""
from pathlib import Path
import csv,json,hashlib,os,sys,statistics
from statistics import mean,median
from PIL import Image,ImageDraw,ImageFont
import numpy as np
os.environ['HF_HUB_OFFLINE']='1'
root=Path('outputs')
hub=root/'experiments'
names=['baseline']+[f'E{i}' for i in range(1,7)]
def read(p):return json.loads(p.read_text('utf8'))
def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (hub/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    (hub/(name+'.json')).write_text(json.dumps(rows,ensure_ascii=False,indent=2),'utf8')
def features(paths):
    import torch
    import torch.nn.functional as F
    from transformers import CLIPImageProcessor,CLIPTokenizer,CLIPTextModel
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    model=Path('models/sd15')
    kw=dict(variant='fp16',dtype=torch.float16,use_safetensors=True,local_files_only=True)
    processor=CLIPImageProcessor.from_pretrained(model/'feature_extractor',local_files_only=True)
    vision=StableDiffusionSafetyChecker.from_pretrained(model/'safety_checker',**kw).eval().cuda()
    text=CLIPTextModel.from_pretrained(model/'text_encoder',**kw).eval().cuda()
    tok=CLIPTokenizer.from_pretrained(model/'tokenizer',local_files_only=True)
    proj=torch.from_numpy(np.fromfile('models/clip_text_projection.f32',dtype='<f4').reshape(768,768)).cuda()
    vectors={}
    with torch.inference_mode():
        for p in paths:
            x=processor(images=Image.open(p).convert('RGB'),return_tensors='pt').pixel_values
            v=vision.visual_projection(vision.vision_model(x.cuda().half())[1]).float()
            vectors[p]=F.normalize(v)[0].cpu().numpy()
        for r in extra:
            tokens=tok(r['prompt'],return_tensors='pt').input_ids.cuda()
            t=F.normalize(F.linear(text(tokens).pooler_output.float(),proj))[0].cpu().numpy()
            r['clip_score']=100*max(0.,float(t@vectors[r['path']]))
    return vectors
def make_sheet(name,items,cols,sz):
    h=sz+29
    im=Image.new('RGB',(cols*(sz+4)+4,h*((len(items)+cols-1)//cols)+4),'#09263e')
    draw=ImageDraw.Draw(im)
    for i,(label,path) in enumerate(items):
        x=i%cols*(sz+4)+4
        y=i//cols*h
        draw.text((x,y+4),label,fill='white',font=ImageFont.truetype('arial.ttf',15))
        im.paste(Image.open(path).convert('RGB').resize((sz,sz),Image.Resampling.LANCZOS),(x,y+25))
    im.save(hub/(name+'.jpg'),quality=95)
def chart(file,title,lines,labels,xticks,limits=None):
    im=Image.new('RGB',(1100,560),'white')
    d=ImageDraw.Draw(im)
    def put(x,y,s,size=18,color='#15314c'):
        d.text((x,y),s,font=ImageFont.truetype('arial.ttf',size),fill=color)
    put(32,22,title,28)
    a,b=limits or (0,max(map(max,lines))*1.13)
    for j in range(6):
        y=470-j*70
        d.line((100,y,1040,y),fill='#d8e1ea')
        put(14,y-10,f'{a+(b-a)*j/5:.3f}',16)
    for j,line in enumerate(lines):
        col=['#126697','#b14818','#00775c'][j]
        put(110+j*300,75,labels[j],20,col)
        pts=[(115+890*i/(len(line)-1),470-350*(v-a)/(b-a)) for i,v in enumerate(line)]
        d.line(pts,fill=col,width=3)
        for index,((x,y),v) in enumerate(zip(pts,line)):
            if len(line)<=6:
                d.ellipse((x-5,y-5,x+5,y+5),fill=col)
                above=v==max(other[index] for other in lines)
                put(x-26,y-27 if above else y+6,f'{v:.3f}',16,col)
    for i,t in enumerate(xticks):put(97+890*i/(len(xticks)-1),495,str(t))
    im.save(hub/(file+'.png'))
def sorted_rows(name):
    return sorted(read(root/name/'results.json'),key=lambda r:(r['prompt_id'],r['seed']))
groups={name:sorted_rows(name) for name in names}
extra=[dict(read(root/name/f'new_{i}.json'),experiment=name) for name in names[1:] for i in [1,2]]
splits={s:[p.as_posix() for p in sorted(Path('data',s).glob('*.png'))] for s in ['train','test']}
assert [len(v) for v in splits.values()]==[32,8]
paths=splits['train']+splits['test']+[r['path'] for rows in groups.values() for r in rows]+[r['path'] for r in extra]
if '--cached' in sys.argv:
    saved=np.load(hub/'features.npz')
    assert list(saved['paths'])==paths
    vec=dict(zip(paths,saved['features']))
    extra=read(hub/'nouveaux.json')
else:
    vec=features(paths)
save('nouveaux',extra)
if '--cached' not in sys.argv:
    np.savez(hub/'features.npz',paths=paths,features=np.stack(list(vec.values())))
summary=[]
allrows=[]
prompts=[]
nearest=[]
for name,rows in groups.items():
    for r in rows:
        r['experiment']=name
        r['cold']=r.get('cold',r['prompt_id']==1 and (name=='E1' or r['seed']==42))
        for s,pics in splits.items():
            sims=[float(vec[r['path']]@vec[p]) for p in pics]
            r[s+'_cos']=max(sims)
            r[s+'_nearest']=pics[int(np.argmax(sims))]
        allrows.append({k:r[k] for k in ('experiment','path','prompt_id','seed','cold','seconds','peak_allocated_bytes','clip_score','train_cos','train_nearest','test_cos','test_nearest')})
    for i in range(6):
        x,y=rows[2*i:2*i+2]
        prompts.append(dict(experiment=name,prompt=i+1,clip=mean([x['clip_score'],y['clip_score']]),diversity=1-float(vec[x['path']]@vec[y['path']])))
    def avg(k):return mean(r[k] for r in rows)
    common=dict(experiment=name,clip_mean=avg('clip_score'),clip_median=median(r['clip_score'] for r in rows),
        seconds=avg('seconds'),cold_count=sum(r['cold'] for r in rows),
        cold_s=mean(r['seconds'] for r in rows if r['cold']),warm_s=mean(r['seconds'] for r in rows if not r['cold']),
        matched_warm_s=mean(r['seconds'] for r in rows if r['prompt_id']>1 and not r['cold']),
        inference_mib=max(r['peak_allocated_bytes'] for r in rows)/2**20,
        train_mean=avg('train_cos'),train_max=max(r['train_cos'] for r in rows),test_mean=avg('test_cos'),test_max=max(r['test_cos'] for r in rows),
        diversity=mean(r['diversity'] for r in prompts[-6:]))
    if name=='baseline':
        save('reference',[common])
        continue
    tr=read(root/name/'training.json')
    logs=table(root/name/'training_metrics.csv')
    summary.append(dict(common,rank=tr.get('rank',4),steps=tr['steps'],trainable=tr['trainable'],size_bytes=tr['weight_bytes'],
        training_s=tr['seconds'],training_without_long_steps_s=sum(float(r['seconds']) for r in logs if float(r['seconds'])<=60),
        long_steps=sum(float(r['seconds'])>60 for r in logs),median_update_s=median(float(r['seconds']) for r in logs),
        training_mib=tr['peak_bytes']/2**20,loss_mean=mean(float(r['loss']) for r in logs),
        new_clip=mean(r['clip_score'] for r in extra if r['experiment']==name)))
    for r in sorted(rows,key=lambda x:-x['train_cos']):
        nearest.extend([(name+' '+Path(r['path']).stem,r['path']),(f"{Path(r['train_nearest']).stem} {r['train_cos']:.3f}",r['train_nearest'])])
save('results',summary)
save('par_prompt',prompts)
save('par_image',allrows)
make_sheet('galerie',[(f"{n} · {r['prompt_id']}/{r['seed']}",r['path']) for i in range(12) for n in names for r in [groups[n][i]]],7,220)
make_sheet('generalisation',[(r['experiment']+' · '+str(r['prompt_id']),r['path']) for r in sorted(extra,key=lambda r:r['prompt_id'])],6,210)
for i in range(3):make_sheet('voisins_'+str(i+1),nearest[i*48:(i+1)*48],8,158)
testitems=[]
for p in splits['test']:
    testitems.append((Path(p).stem,p))
    for name in names[1:]:
        v,x=max((float(vec[p]@vec[r['path']]),r['path']) for r in groups[name])
        testitems.append((f'{name} · {v:.3f}',x))
make_sheet('test',testitems,7,155)
for k,title,file in [('clip_mean','CLIP moyen sur les 12 paires prompt et graine','clip'),('training_s','Temps cumulé des mises à jour en minutes','cout'),('size_bytes','Taille des adaptateurs en Mio','tailles')]:
    line=[r[k]/({'training_s':60,'size_bytes':2**20}.get(k,1)) for r in summary]
    chart(file,title,[line],['E1 à E6'],names[1:],(min(line)-.4,max(line)+.4) if k=='clip_mean' else None)
chart('similarite','Similarité cosinus au voisin d’entraînement le plus proche',[[r[k] for r in summary] for k in ['train_mean','train_max']],['Moyenne','Maximum'],names[1:],(.7,1.0))
chart('cout_sensibilite','Durées cumulées en minutes · hors mises à jour de plus de 60 s',[[r['training_without_long_steps_s']/60 for r in summary]],['Analyse de sensibilité'],names[1:])
vals=[r['clip_mean'] for r in summary]
limits=(min(vals)-.4,max(vals)+.4)
chart('rang','Influence du rang sur le CLIP moyen',[vals[::2],vals[1::2]],['500 étapes','1 000 étapes'],[4,8,16],limits)
chart('etapes','Influence des étapes sur le CLIP moyen',[vals[i:i+2] for i in [0,2,4]],['Rang 4','Rang 8','Rang 16'],[500,1000],limits)
loss=[[float(r['loss']) for r in table(root/n/'training_metrics.csv')] for n in ['E2','E4','E6']]
chart('loss','Loss par rang · moyenne mobile sur 50 mises à jour',[np.convolve(l,np.ones(50)/50,'valid') for l in loss],['Rang 4','Rang 8','Rang 16'],[50,240,430,620,810,1000])
print('Tableaux et galeries prêts')
