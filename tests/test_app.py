"""Tests hors ligne sans lancer de diffusion."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
from app_ui.data import ROOT,history,table,reference
from app_ui.inference import Engine
from PIL import Image
at=AppTest.from_file('app.py',default_timeout=60)
def check():
    at.run()
    assert not at.exception,[x.message for x in at.exception]
    assert len(at.sidebar.button)==5
    print('Page',at.session_state['page'],'OK',flush=True)
check()
at.button(key='nav1').click()
check()
assert 'Générateur' in at.title[0].value
at.selectbox(key='exemple').select(2)
check()
assert 'Multicolored' in at.text_area[0].value
at.selectbox[1].select('E3')
at.slider[0].set_value(.5)
check()
assert at.slider[0].value==.5
at.selectbox[1].select('baseline')
check()
assert at.slider[0].disabled
at.text_area[0].set_value(' ')
next(b for b in at.button if b.label=='Générer l’image').click()
check()
assert at.error
at.button(key='nav0').click()
check()
next(b for b in at.button if b.label=='Comparer les modèles').click()
check()
at.selectbox[0].select(6)
at.selectbox[1].select(123)
at.slider[0].set_value(72)
check()
at.radio[0].set_value('Comparaison personnalisée')
check()
at.button(key='nav3').click()
check()
at.selectbox[0].select(16)
at.selectbox[1].select(1000)
check()
assert len(at.dataframe[0].value)==1
at.button(key='nav4').click()
check()
at.radio[0].set_value('Test')
check()
assert len([b for b in at.button if b.key.startswith('photo')])==8
at.text_input[0].set_value('xxxyyyzzz')
check()
assert at.info
at.text_input[0].set_value('star')
check()
at.button(key='nav0').click()
check()
next(b for b in at.button if b.label=='Découvrir le générateur').click()
check()
assert at.session_state['page']==1
for r in table('data/metadata.csv'):
    with Image.open(ROOT/'data'/r['split']/r['file_name']) as im:im.verify()
for i in range(1,7):
    for seed in [42,123]:
        for m in ['baseline']+[f'E{k}' for k in range(1,7)]:
            r=reference(m,i,seed)
            assert (ROOT/r['path']).exists() and r['seed']==seed
for r in history():
    assert (ROOT/r['path']).read_bytes().startswith(b'\x89PNG')
assert len(at.get('download_button'))>=2
engine=Engine()
engine.lock.acquire()
try:engine.render([dict(prompt='a',model='E1',lora_scale=1.)],None)
except RuntimeError as ex:assert 'en cours' in str(ex)
else:raise AssertionError()
print('Navigation, filtres, téléchargements proposés, fichiers et verrou OK')
