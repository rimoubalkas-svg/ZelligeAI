"""Graphiques et tableaux dérivés exclusivement des journaux de calcul."""
from pathlib import Path
import json,csv,statistics,sys
from PIL import Image,ImageDraw,ImageFont
import numpy as np
out=Path('outputs/E1')
def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def text(draw,x,y,label,size=18,fill='#102c47'):
    draw.text((x,y),label,fill=fill,font=ImageFont.truetype('arial.ttf',size))
def chart(file,title,series,labels,step):
    im=Image.new('RGB',(1080,550),'white')
    d=ImageDraw.Draw(im)
    text(d,30,20,title,29)
    maximum=max(max(s) for s in series)*1.05
    for i in range(6):
        y=460-70*i
        d.line((90,y,1025,y),fill='#d1dfe2')
        text(d,15,y-10,f'{maximum*i/5:.3f}',16)
    for j,s in enumerate(series):
        color=['#37668e','#b85e0a'][j]
        text(d,100+j*345,68,labels[j],19,color)
        points=[(90+930*i/(len(s)-1),460-350*v/maximum) for i,v in enumerate(s)]
        d.line(points,fill=color,width=2+j)
        for i,(x,y) in enumerate(points):
            if len(s)<20:d.ellipse((x-4,y-4,x+4,y+4),fill=color)
            if j==0 and (i==0 or (i+1)%step==0):
                text(d,x-8,475,str(i+1) if step>1 else f'{i//2+1}/{[42,123][i%2]}',15)
    text(d,425,513,'Mise à jour AdamW' if step>1 else 'Prompt / graine')
    im.save(out/file)
hist=read('training_metrics.csv')
loss=[float(x['loss']) for x in hist]
chart('loss.png','E1  /  Erreur quadratique sur le bruit',[loss,[statistics.mean(loss[max(0,i-24):i+1]) for i in range(len(loss))]],['Loss par mise à jour','Moyenne mobile sur 25 étapes'],50)
if '--loss' in sys.argv:sys.exit()
def results(name):
    return sorted(json.loads(Path('outputs',name,'results.json').read_text('utf8')),key=lambda r:(r['prompt_id'],r['seed']))
a,b=results('baseline'),results('E1')
chart('clip.png','Correspondance texte–image  /  CLIP',[ [r['clip_score'] for r in rows] for rows in (a,b)],['Référence','E1 · intensité 1'],1)
def gallery(file,items,cols,size):
    im=Image.new('RGB',((size+10)*cols+10,(size+44)*((len(items)+cols-1)//cols)+8),'#082941')
    d=ImageDraw.Draw(im)
    for k,(label,p) in enumerate(items):
        x,y=10+k%cols*(size+10),k//cols*(size+44)
        text(d,x,y+7,label,17,'white')
        im.paste(Image.open(p).convert('RGB').resize((size,size),Image.Resampling.LANCZOS),(x,y+35))
    im.save(out/file,quality=96)
items=[]
with (out/'comparaison.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['prompt','seed','baseline_s','E1_s','baseline_clip','E1_clip','baseline_peak_bytes','E1_peak_bytes'])
    for r,s in zip(a,b):
        assert all(r[k]==s[k] for k in ['prompt','seed','negative_prompt','scheduler','guidance_scale','num_inference_steps','width','height','revision'])
        w.writerow([r['prompt_id'],r['seed'],r['seconds'],s['seconds'],r['clip_score'],s['clip_score'],r['peak_allocated_bytes'],s['peak_allocated_bytes']])
        for label,m in [('Référence',r),('E1',s)]:
            items.append((f"P{m['prompt_id']} · {m['seed']}   {label}",m['path']))
gallery('comparaison_avant_apres.jpg',items,4,300)
gallery('intensite_lora.jpg',[(f'Intensité {s:.1f}',out/('p01_s42.png' if s==1 else f'scale_{s:.1f}.png')) for s in (0,.5,1,1.5)],4,350)
gallery('nouveaux.jpg',[(label,out/f'new_{i}.png') for i,label in enumerate(['Fontaine de jardin','Frise terre cuite et ivoire'],1)],2,420)
sim=read('similarity.csv')
e=sorted([x for x in sim if x['model']=='E1'],key=lambda x:-float(x['cosine']))
gallery('voisins.jpg',[(label,p) for r in e for label,p in [(Path(r['image']).stem,r['image']),(f"{Path(r['nearest']).stem}   {float(r['cosine']):.3f}",r['nearest'])]],4,210)
diff=np.abs(np.asarray(Image.open(a[0]['path']),dtype=float)-np.asarray(Image.open(out/'scale_0.0.png'),dtype=float))
summary={'zero_max':float(diff.max()),'zero_mae':float(diff.mean()),'changed_pixels':int((diff>0).any(axis=2).sum()),
         'first50':statistics.mean(loss[:50]),'last50':statistics.mean(loss[-50:]),'mean_loss':statistics.mean(loss)}
for name,rows in [('baseline',a),('E1',b)]:
    cos=[float(r['cosine']) for r in sim if r['model']==name]
    summary[name]=dict(clip=statistics.mean(r['clip_score'] for r in rows),seconds=statistics.mean(r['seconds'] for r in rows),
        median=statistics.median(r['seconds'] for r in rows),peak_mib=max(r['peak_allocated_bytes'] for r in rows)/2**20,
        similarity=statistics.mean(cos),max_similarity=max(cos))
summary['clip_gains']=sum(s['clip_score']>r['clip_score'] for r,s in zip(a,b))
(out/'summary.json').write_text(json.dumps(summary,indent=2),'utf8')
print(summary)
