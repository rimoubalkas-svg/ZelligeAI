"""Score image-texte CLIP, sans interférence avec les chronométrages."""
import json, csv, hashlib, os
from pathlib import Path
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker

import sys
e1='--e1' in sys.argv
out=Path('outputs/E1' if e1 else 'outputs/baseline')
if '--experiment' in sys.argv:
    out=Path('outputs')/sys.argv[sys.argv.index('--experiment')+1]
model=Path('models/sd15')
proj=Path('models/clip_text_projection.f32')
metadata=json.loads(proj.with_suffix('.json').read_text('utf8'))
assert hashlib.sha256(proj.read_bytes()).hexdigest()==metadata['sha256']
projection=torch.from_numpy(np.fromfile(proj,dtype='<f4').reshape(768,768)).cuda()
kwargs=dict(variant='fp16',dtype=torch.float16,use_safetensors=True,local_files_only=True)
text=CLIPTextModel.from_pretrained(model/'text_encoder',**kwargs).eval().cuda()
vision=StableDiffusionSafetyChecker.from_pretrained(model/'safety_checker',**kwargs).eval().cuda()
processor=CLIPImageProcessor.from_pretrained(model/'feature_extractor',local_files_only=True)
tokenizer=CLIPTokenizer.from_pretrained(model/'tokenizer',local_files_only=True)
records=sorted(out.glob('p??_s*.json'))
assert len(records)==12
rows=[]
with torch.inference_mode():
    for p in records:
        row=json.loads(p.read_text('utf8'))
        tokens=tokenizer(row['prompt'],return_tensors='pt').input_ids.cuda()
        assert tokens.shape[-1]<=77
        t=F.linear(text(tokens).pooler_output.float(),projection)
        pixels=processor(images=Image.open(row['path']).convert('RGB'),return_tensors='pt').pixel_values
        v=vision.visual_projection(vision.vision_model(pixels.cuda().half())[1]).float()
        score=100*max(F.cosine_similarity(t,v).item(),0.)
        assert np.isfinite(score) and 0<score<=100
        row['clip_score']=score
        rows.append(row)
        print(p.stem,round(score,3),flush=True)
with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(out/'results.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),'utf8')
if e1:
    @torch.inference_mode()
    def visual(p):
        x=processor(images=Image.open(p).convert('RGB'),return_tensors='pt').pixel_values
        return F.normalize(vision.visual_projection(vision.vision_model(x.cuda().half())[1]).float())
    train=sorted(Path('data/train').glob('*.png'))
    assert len(train)==32
    features=torch.cat([visual(p) for p in train])
    nearest=[]
    for label,items in [('baseline',json.loads(Path('outputs/baseline/results.json').read_text('utf8'))),('E1',rows)]:
        for row in items:
            sims=(visual(row['path'])@features.T).flatten()
            i=int(sims.argmax())
            nearest.append(dict(model=label,image=row['path'],nearest=train[i].as_posix(),cosine=sims[i].item()))
    with (out/'similarity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(nearest[0]))
        w.writeheader()
        w.writerows(nearest)
