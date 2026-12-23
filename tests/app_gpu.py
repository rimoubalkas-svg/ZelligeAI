"""Validation explicite, trois rendus locaux. Ne fait pas partie du démarrage."""
import sys,json,socket
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app_ui.data import ROOT,BASE,history
from app_ui.inference import Engine
from PIL import Image
import numpy as np
def offline(self,address):
    raise AssertionError('Connexion réseau inattendue')
socket.socket.connect=offline
engine=Engine()
def job(model,scale,n=25):
    return dict(prompt=BASE['prompts'][0],negative_prompt=BASE['negative_prompt'],num_inference_steps=n,guidance_scale=7.5,seed=42,model=model,lora_scale=scale)
def progress(f,t):
    if f in (0.,1.):print(t,flush=True)
first=engine.render([job('E3',.5,5)],progress)
pid=id(engine.pipe)
engine.select('E1',0.)
assert all(m.scaling['E1']==m.scaling['E3']==0 for m in engine.layers)
pair=engine.render([job('baseline',0.),job('E1',1.)],progress)
assert id(engine.pipe)==pid and all(m.scaling['E1']==m.scaling['E3']==0 for m in engine.layers)
for r in first+pair:
    p=ROOT/r['path']
    im=Image.open(p)
    assert im.size==(512,512) and r in list(history())
    print(r['model'],r['seconds'],r['peak_allocated_bytes']/2**20,r['path'],flush=True)
    if r in pair:
        a=np.asarray(im,dtype=int)
        b=np.asarray(Image.open(ROOT/'outputs'/r['model']/'p01_s42.png'),dtype=int)
        print('Écart pixels',np.max(abs(a-b)),np.mean(abs(a-b)))
        assert np.array_equal(a,b)
