"""Récupération partielle de la seule matrice manquante de CLIP ViT-L/14."""
import requests, json, struct, hashlib
from pathlib import Path
url='https://huggingface.co/openai/clip-vit-large-patch14/resolve/32bd64288804d66eefd0ccbe215aa642df71cc41/model.safetensors'
def chunk(a,b):
    with requests.get(url,headers={'Range':f'bytes={a}-{b-1}'},stream=True,timeout=25) as r:
        assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {a}-{b-1}/'),r.status_code
        assert len(r.content)==b-a
        return r.content
header=chunk(0,262144)
start=8+struct.unpack('<Q',header[:8])[0]
assert start<len(header)
info=json.loads(header[8:start])['text_projection.weight']
assert info['dtype']=='F32' and info['shape']==[768,768]
a,b=info['data_offsets']
payload=chunk(start+a,start+b)
p=Path('models/clip_text_projection.f32')
p.write_bytes(payload)
p.with_suffix('.json').write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(payload).hexdigest(),offset=start+a,**info),indent=2),'utf8')
print(len(payload))
