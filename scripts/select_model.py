"""Sélection hors ligne sur résultats existants, sans génération."""
import csv,json,hashlib,yaml,statistics
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/'outputs/experiments'
out=ROOT/'outputs/evaluation'
out.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def config(n):return yaml.safe_load((ROOT/'config'/f'{n}.yaml').read_text(encoding='utf8'))
def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
criteria=['clip_mean','test_mean','new_clip','diversity','train_mean','training_without_long_steps_s','matched_warm_s','size_bytes']
profiles={'Équilibre':[30,10,15,15,10,8,5,7],
          'Généralisation':[20,15,25,10,10,8,7,5],
          'Diversité et prudence':[20,10,10,25,20,5,5,5],
          'Ressources':[20,10,10,10,10,15,15,10],
          'Poids égaux':[12.5]*8}
def consolidate():
    records=[]
    for r in read(src/'reference.json')+read(src/'results.json'):
        name=r['experiment']
        d=ROOT/'outputs'/name
        if name!='baseline':
            cfg=config(name.lower())
            tr=read(d/'training.json')
            with (d/'training_metrics.csv').open() as f:hist=list(csv.DictReader(f))
            assert len(hist)==cfg['updates']==r['steps']
            assert r['rank']==cfg['rank']==cfg['alpha']
            r.update(alpha=cfg['alpha'],loss_finale=float(hist[-1]['loss']),pourcentage=tr['percent'],total=tr['total'])
        fields='experiment rank alpha steps trainable total pourcentage loss_finale loss_mean clip_mean clip_median new_clip diversity train_mean train_max test_mean test_max training_s training_without_long_steps_s long_steps seconds cold_s cold_count warm_s matched_warm_s training_mib inference_mib size_bytes'.split()
        records.append({k:r.get(k,'ND' if k=='new_clip' else 'SO') for k in fields})
    save('comparaison_finale',records)
    return records[1:]
def rank(rows,weights):
    assert sum(weights)==100
    points=[]
    for r in rows:
        part={}
        for i,(k,w) in enumerate(zip(criteria,weights)):
            a,b=min(x[k] for x in rows),max(x[k] for x in rows)
            part[k]=w*((r[k]-a if i<4 else b-r[k])/(b-a) if b>a else .5)
        points.append(dict(experience=r['experiment'],score=sum(part.values()),**part))
    return [dict(rang=i,**r) for i,r in enumerate(sorted(points,key=lambda x:-x['score']),1)]
def plot(results):
    im=Image.new('RGB',(1190,586),'#f5f9fb')
    d=ImageDraw.Draw(im)
    def label(x,y,s,size=20,color='#142e48'):
        d.text((x,y),s,font=ImageFont.truetype('arial.ttf',size),fill=color)
    label(34,24,'Sensibilité du classement aux pondérations',31)
    label(34,75,'Chaque cellule donne le rang et le score sur 100. Les premières places sont en turquoise.',19)
    for j in range(6):label(359+137*j,129,'E'+str(j+1),22)
    for i,(profile,ranking) in enumerate(results.items()):
        y=175+74*i
        label(34,y+17,profile)
        for r in ranking:
            x=314+137*(int(r['experience'][1])-1)
            d.rounded_rectangle((x,y,x+127,y+59),7,fill='#08766d' if r['rang']==1 else '#dce8f0')
            label(x+14,y+16,f"{r['rang']}  ·  {r['score']:.2f}".replace('.',','),19,'white' if r['rang']==1 else '#142e48')
    im.save(out/'sensibilite.png')
    im=Image.new('RGB',(1150,590),'white')
    d=ImageDraw.Draw(im)
    label(32,20,'Score équilibré · contribution de chaque critère',29)
    colors=['#16456a','#137882','#68ab99','#dac270','#cb7545','#983f4a','#73588b','#9cacc4']
    for j,s in enumerate(['Texte','Domaine','Nouveaux prompts','Diversité','Prudence','Entraînement','Inférence','Taille']):
        x=35+j%4*275;y=79+j//4*36
        d.rectangle((x,y,x+21,y+21),fill=colors[j]);label(x+31,y-1,s)
    for i,r in enumerate(results['Équilibre']):
        x=100;y=177+i*65
        label(34,y+6,r['experience'],22)
        for k,col in zip(criteria,colors):
            stop=x+11.8*r[k]
            if stop>x:d.rectangle((x,y,stop,y+40),fill=col)
            x=stop
        label(x+12,y+7,f"{r['score']:.2f}".replace('.',','))
    im.save(out/'classement.png')
def main():
    rows=consolidate()
    res={k:rank(rows,v) for k,v in profiles.items()}
    save('classement',res['Équilibre'])
    save('analyse_sensibilite',[dict(profil=p,**r) for p,rs in res.items() for r in rs])
    save('ponderations',[dict(profil=k,**dict(zip(criteria,v))) for k,v in profiles.items()])
    plot(res)
    for k,rs in res.items():print(k,[(r['experience'],round(r['score'],3)) for r in rs])
    best=res['Équilibre'][0]['experience']
    if not all((ROOT/'outputs'/best/f'scale_{v:.1f}.json').exists() for v in [0,.5,1.5]):
        raise ValueError('Réexaminer les intensités du modèle classé premier avant de publier le choix.')
    p=Path('models/lora')/best/'pytorch_lora_weights.safetensors'
    b=config('baseline')
    meta=config(best.lower())
    selection=dict(experiment=best,adapter_path=p.as_posix(),adapter_sha256=hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),
        rank=meta['rank'],alpha=meta['alpha'],training_steps=meta['updates'],lora_scale=1.0,
        base_model=b['model'],base_path=meta['model'],revision=b['revision'],variant='fp16',offload='model',
        inference={k:b[k] for k in ['scheduler','dtype','width','height','batch_size','num_inference_steps','guidance_scale','negative_prompt']},
        default_seed=42,alternative=res['Équilibre'][1]['experience'],
        justification='Premier du profil équilibré. Bonne correspondance texte-image sur les douze références, diversité et adaptateur compact. Intensité 1 validée sur la série complète. Le profil de généralisation favorise une autre configuration.')
    (ROOT/'config/selected_model.yaml').write_text(yaml.safe_dump(selection,allow_unicode=True,sort_keys=False),'utf8')
if __name__=='__main__':main()
