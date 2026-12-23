import secrets
import streamlit as st
from .components import heading,stats,markup,card,goto,uri,fmt,download,choose_pair,render
from .data import ROOT,BASE,CFG,STYLES,MODELS,LABELS,history,reference,table

def home():
    photo=next(r for r in table('data/metadata.csv') if r['index']=='89')
    pic=uri('data/'+photo['split']+'/'+photo['file_name'])
    markup(f"""<div class="hero" style="background-image:linear-gradient(95deg,#102B46 8%,#102B46f7 37%,#102B46bb 55%,#102B4610 89%),url('{pic}')">
    <div class="kicker">✦ &nbsp; Maroc &nbsp; / &nbsp; Atelier de création</div>
    <div class="title">Zellige<span>AI</span></div>
    <div class="claim">L’art marocain rencontre l’intelligence artificielle.</div>
    <div class="intro">Des rosaces de Fès aux patios de Marrakech, explorez les couleurs et la géométrie du zellige. Créez votre motif à partir de quelques mots.</div></div>""")
    st.caption(f"Bannière · [{photo['author']}]({photo['page']}) · [{photo['license']}]({photo['license_url']}) · détail recadré")
    a,b=st.columns(2)
    a.button('Découvrir le générateur',on_click=goto,args=(1,),type='primary',width='stretch',icon=':material/auto_awesome:')
    b.button('Comparer les modèles',on_click=goto,args=(2,),width='stretch',icon=':material/compare:')
    stats([('40','Photographies'),('6','Configurations LoRA'),('3,08 Mio','Adaptateur E1')])
    st.header('Sélection de l’atelier',anchor=False)
    for col,(n,i,s,t) in zip(st.columns(4),[('E1',1,42,'Bleu de Fès'),('E3',2,42,'Jardin émeraude'),('E1',3,42,'Éclats de terre'),('E3',5,123,'Or et turquoise')]):
        with col:card(reference(n,i,s)['path'],t,f'{n}  ·  Graine {s}')
    st.header('Du texte au motif',anchor=False)
    for col,(title,text) in zip(st.columns(2),[('01   Stable Diffusion','Le modèle part du bruit associé à une graine. À chaque étape, votre description guide la formation des formes et des couleurs.'),('02   Adaptation LoRA','Un petit ensemble de poids appris sur 32 photographies influence les joints, les tesselles et les rosaces. La géométrie reste une interprétation visuelle.')]):
        with col.container(border=True):
            st.subheader(title,anchor=False)
            st.write(text)

def make_job(prompt,model,scale,seed,steps=25,guidance=7.5,negative=BASE['negative_prompt']):
    return dict(prompt=prompt.strip(),negative_prompt=negative,model=model,lora_scale=scale if model!='baseline' else 0.,seed=seed,num_inference_steps=steps,guidance_scale=guidance)

def show_record(r,key):
    st.image(str(ROOT/r['path']),width=512)
    st.caption(f"{MODELS[r['model']]} · Intensité {r['lora_scale']:g} · Graine {r['seed']} · {r['num_inference_steps']} étapes · {fmt(r['seconds'])} s")
    st.write(r['prompt'])
    download(r,key)

def generator():
    heading('Création · 512 × 512','Générateur d’images')
    left,right=st.columns([1,1],gap='large')
    with left.container(border=True):
        def example():
            st.session_state.description=BASE['prompts'][st.session_state.exemple]
        st.selectbox('Exemples de prompts',range(6),format_func=lambda n:LABELS[n],key='exemple',on_change=example)
        prompt=st.text_area('Description du motif',BASE['prompts'][0],height=110,key='description',max_chars=1200)
        st.caption('Stable Diffusion 1.5 comprend généralement mieux les prompts en anglais. Le texte est utilisé sans traduction automatique.')
        styles=st.multiselect('Styles à ajouter',list(STYLES),placeholder='Conserver le prompt seul')
        negative=st.text_area('Prompt négatif · éléments à éviter',BASE['negative_prompt'],height=75)
        model=st.selectbox('Modèle',list(MODELS),format_func=MODELS.get)
        level=st.slider('Intensité LoRA',0.,1.5,CFG['lora_scale'],.1,disabled=model=='baseline')
        a,b=st.columns(2)
        steps=a.slider('Étapes',5,50,25)
        guide=b.slider('Guidage',1.,15.,7.5,.5)
        random=st.checkbox('Graine aléatoire')
        seed=st.number_input('Graine',0,4294967295,42,disabled=random)
        if st.button('Générer l’image',type='primary',icon=':material/auto_awesome:',width='stretch'):
            if not prompt.strip():st.error('Décrivez le motif souhaité.')
            else:
                job=make_job(', '.join([prompt.strip()]+[STYLES[s] for s in styles]),model,level,secrets.randbits(32) if random else seed,steps,guide,negative)
                result=render([job])
                if result:st.session_state.last=result[0]
    with right:
        if 'last' in st.session_state:
            st.subheader('Votre dernière création',anchor=False)
            show_record(st.session_state.last,'last')
        else:
            card(reference('E1',1,42)['path'],'Rosace en bleu','Exemple existant · E1 · Graine 42')
            st.caption('Le premier rendu charge les poids locaux. Seul le bouton de génération démarre le calcul.')
    records=list(history())
    st.header('Historique local',anchor=False)
    if records:
        idx=st.selectbox('Créations enregistrées',range(len(records)),format_func=lambda i:f"{records[i]['date'][:19].replace('T',' · ')} — {MODELS[records[i]['model']]} — {records[i]['seed']}")
        with st.expander('Consulter et télécharger la création'):
            show_record(records[idx],'history')
    else:st.info('Votre première création apparaîtra ici.')

def pair(rows):
    a,b=rows
    keys=['seed','prompt','negative_prompt','num_inference_steps','guidance_scale','width','height','scheduler']
    if any(a[k]!=b[k] for k in keys):
        st.error('Les paramètres diffèrent. Comparaison contrôlée impossible.')
        return
    st.write(a['prompt'])
    st.caption(f"Graine {a['seed']} · 512 × 512 · {a['num_inference_steps']} étapes · Guidage {fmt(a['guidance_scale'])} · PNDM · Intensité E1 {fmt(b['lora_scale'])}")
    with st.expander('Prompt négatif'):st.text(a['negative_prompt'])
    for col,r,name in zip(st.columns(2),rows,['Avant · Original','Après · E1']):
        with col:
            st.subheader(name,anchor=False)
            st.image(str(ROOT/r['path']),width='stretch')
            detail=' · CLIP '+fmt(r['clip_score']) if r.get('clip_score') is not None else ''
            st.caption(fmt(r['seconds'])+' s'+detail)
            download(r,name,False)
    st.subheader('Révéler le motif',anchor=False)
    pos=st.slider('Part visible du modèle E1 (%)',0,100,50)
    markup(f"""<div style="position:relative;max-width:550px;margin:auto;border-radius:16px;overflow:hidden">
    <img alt="Original" style="display:block;width:100%" src="{uri(a['path'])}">
    <img alt="E1" style="position:absolute;inset:0;width:100%;clip-path:inset(0 {100-pos}% 0 0)" src="{uri(b['path'])}">
    <div style="position:absolute;top:0;bottom:0;left:{pos}%;border-left:3px solid #D4AF37"></div></div>""")

def compare():
    heading('Même texte · Même graine','Comparaison avant/après')
    mode=st.radio('Mode',['Galerie de référence','Comparaison personnalisée'],horizontal=True)
    if mode=='Galerie de référence':
        i,s=choose_pair('comp')
        pair([reference(n,i,s) for n in ('baseline','E1')])
    else:
        prompt=st.text_area('Description commune',BASE['prompts'][0])
        a,b=st.columns(2)
        seed=a.number_input('Graine commune',0,4294967295,42)
        scale=b.slider('Intensité E1',0.,1.5,1.,.1)
        st.caption('Les deux rendus se succèdent à 512 × 512, 25 étapes et guidage 7,5. Chaque résultat est enregistré dans l’historique.')
        if st.button('Générer les deux images',type='primary'):
            results=render([make_job(prompt,n,scale,seed) for n in ('baseline','E1')])
            if results:st.session_state.pair=results
        if 'pair' in st.session_state:
            st.caption('Dernière comparaison enregistrée')
            pair(st.session_state.pair)
