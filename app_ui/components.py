import base64,json,html
import streamlit as st
from .data import ROOT,MODELS,reference,LABELS
from .inference import Engine
ASSETS=ROOT/'app_ui/assets'
PAGES=['Accueil',"Générateur d'images",'Comparaison avant/après','Expérimentations','Dataset']
@st.cache_resource
def engine():return Engine()
@st.cache_data(max_entries=64,show_spinner=False)
def uri(path):
    p=ROOT/path
    typ={'.svg':'svg+xml','.jpg':'jpeg'}.get(p.suffix,'png')
    return f'data:image/{typ};base64,'+base64.b64encode(p.read_bytes()).decode()
def markup(s):st.markdown(s,unsafe_allow_html=True)
def goto(n):st.session_state.page=n
def sidebar():
    markup('<style>'+(ASSETS/'style.css').read_text('utf8')+'</style>')
    st.session_state.setdefault('page',0)
    with st.sidebar:
        markup(f'<div class="brand"><img src="{uri(ASSETS/"logo.svg")}"><div>Zellige<span>AI</span></div></div><div class="sidehint">Atelier numérique</div>')
        for i,(name,icon) in enumerate(zip(PAGES,['home','auto_awesome','compare','science','grid_view'])):
            st.button(name,icon=f':material/{icon}:',key=f'nav{i}',type='primary' if st.session_state.page==i else 'secondary',on_click=goto,args=(i,),width='stretch')
        st.divider()
        markup('<div class="sidehint">◆ &nbsp; Modèle sélectionné</div>')
        st.markdown('**E1 · LoRA de rang 4**')
        st.caption('Stable Diffusion 1.5  ·  512 × 512\n\nCalcul local sur GPU · Hors ligne')
    return st.session_state.page
def heading(k,t):
    markup(f'<div class="kicker">✦ &nbsp; {k}</div>')
    st.title(t,anchor=False)
def stats(items):
    markup('<div class="stats">'+''.join(f'<div class="stat"><strong>{v}</strong><small>{t}</small></div>' for v,t in items)+'</div>')
def card(p,title,sub):
    markup(f'<article class="card"><img src="{uri(p)}" alt="{html.escape(title)}"><div>{html.escape(title)}<small>{html.escape(sub)}</small></div></article>')
def fmt(x):return f'{x:.2f}'.replace('.',',')
def download(r,key,params=True):
    p=ROOT/r['path']
    st.download_button('Télécharger en PNG',p.read_bytes(),p.name,'image/png',key=key+'png',width='stretch',on_click='ignore')
    if params:st.download_button('Télécharger les paramètres',json.dumps(r,ensure_ascii=False,indent=2).encode(),p.stem+'.json','application/json',key=key+'json',width='stretch',on_click='ignore')
def choose_pair(key):
    a,b=st.columns([3,1])
    i=a.selectbox('Motif de référence',range(1,7),format_func=lambda n:LABELS[n-1],key=key+'prompt')
    seed=b.selectbox('Graine',[42,123],key=key+'seed')
    return i,seed
def render(jobs):
    bar=st.progress(0,text='Préparation…')
    try:return engine().render(jobs,lambda f,t:bar.progress(f,text=t))
    except Exception as e:st.error(str(e))
    finally:bar.empty()
