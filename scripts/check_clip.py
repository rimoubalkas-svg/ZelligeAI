"""Vérification ponctuelle des poids des deux encodeurs face à la révision CLIP."""
from pathlib import Path
import json,struct,requests,numpy as np
from safetensors import safe_open
url=json.loads(Path('models/clip_text_projection.json').read_text())['url']
def read(a,n):
    with requests.get(url,headers={'Range':f'bytes={a}-{a+n-1}'},stream=True,timeout=20) as r:
        assert r.status_code==206 and len(r.content)==n
        return r.content
buf=read(0,262144)
start=8+struct.unpack('<Q',buf[:8])[0]
header=json.loads(buf[8:start])
results={}
for folder,key in [('text_encoder','text_model.encoder.layers.11.mlp.fc2.weight'),('safety_checker','vision_model.encoder.layers.23.mlp.fc2.weight'),('safety_checker','visual_projection.weight')]:
    local=key.replace('vision_model.encoder','vision_model.vision_model.encoder')
    with safe_open(f'models/sd15/{folder}/model.fp16.safetensors',framework='np') as f:
        x=f.get_tensor(local).flatten()[:1024]
    assert header[key]['dtype']=='F32'
    y=np.frombuffer(read(start+header[key]['data_offsets'][0],4096),dtype='<f4').astype('float16')
    results[key]=float((x==y).mean())
print(results)
Path('outputs/baseline/clip_check.json').write_text(json.dumps(results,indent=2))
