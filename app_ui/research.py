import streamlit as st
import pandas as pd
from .components import heading,stats,choose_pair,card,fmt
from .data import ROOT,table,reference

def dataset():
    heading('Collection photographique','Dataset')
    rows=table('data/metadata.csv')
    stats([(str(len(rows)),'Photographies'),(str(sum(r['split']=='train' for r in rows)),'Entraînement'),(str(sum(r['split']=='test' for r in rows)),'Test'),('512 × 512','Pixels')])
    a,b=st.columns(2)
    split=a.radio('Ensemble',['Toutes','Entraînement','Test'],horizontal=True)
    query=b.text_input('Rechercher dans les légendes',placeholder='Ex. blue, star, ochre…')
    found=[r for r in rows if (split=='Toutes' or r['split']==('train' if split=='Entraînement' else 'test')) and query.strip().casefold() in r['text'].casefold()]
    st.caption(f'{len(found)} image(s) · Wikimedia Commons · Légendes originales en anglais')
    if not found:
        st.info('Aucun motif correspondant. Essayez une couleur en anglais.')
        return
    def name(r):return 'Motif '+r['index']+' · '+('Test' if r['split']=='test' else 'Entraînement')
    def path(r):return 'data/'+r['split']+'/'+r['file_name']
    lookup={r['index']:r for r in found}
    if st.session_state.get('preview') not in lookup:st.session_state.preview=found[0]['index']
    selected=st.selectbox('Aperçu agrandi',list(lookup),format_func=lambda k:name(lookup[k]),key='preview')
    r=lookup[selected]
    a,b=st.columns([1,1.3])
    a.image(str(ROOT/path(r)),width=460)
    with b.container(border=True):
        st.subheader(name(r),anchor=False)
        st.caption('LÉGENDE ORIGINALE')
        st.write(r['text'])
        st.markdown('**Photographie**')
        st.text(r['credit'] or r['author'])
        if r['credit'] and r['author']!=r['credit']:st.text(r['author'])
        st.markdown(f"[Wikimedia Commons]({r['page']}) · [Fichier original]({r['url']}) · [{r['license']}]({r['license_url']})")
        st.caption('Recadrage carré et réduction à 512 pixels. Conservez les crédits et les conditions de la licence indiquée.')
    def select(k):st.session_state.preview=k
    st.header('Photographies',anchor=False)
    for j in range(0,len(found),4):
        for col,x in zip(st.columns(4),found[j:j+4]):
            with col:
                st.image(str(ROOT/path(x)),width='stretch')
                st.button(name(x),key='photo'+x['index'],on_click=select,args=(x['index'],),width='stretch')
                st.caption(f"{x['author']} · [{x['license']}]({x['license_url']}) · [Source]({x['page']})")

def experiments():
    heading('Laboratoire · Données mesurées','Expérimentations')
    results=pd.read_csv(ROOT/'outputs/experiments/results.csv')
    a,b=st.columns(2)
    rank=a.selectbox('Rang',['Tous',4,8,16])
    steps=b.selectbox('Étapes d’entraînement',['Toutes',500,1000])
    df=results.copy()
    if rank!='Tous':df=df[df['rank']==rank]
    if steps!='Toutes':df=df[df.steps==steps]
    df=df.set_index('experiment')
    df.index.name='Modèle'
    st.subheader('Qualité et généralisation',anchor=False)
    quality=df[['clip_mean','new_clip','diversity','train_mean','train_max','test_mean']].copy()
    quality.columns=['CLIP','CLIP inédit','Diversité','Train moyen','Train max.','Test moyen']
    st.dataframe(quality.round(3),width='stretch')
    st.bar_chart(quality[['CLIP','CLIP inédit']],stack=False,color=['#087F8C','#1746A2'],height=250)
    st.caption('CLIP mesure la proximité entre texte et image. Le score inédit porte sur deux textes supplémentaires. La diversité compare deux graines. Les colonnes train et test indiquent la proximité visuelle au voisin le plus proche. Une valeur élevée ne prouve pas une copie.')
    st.subheader('Coût sur la RTX 2050',anchor=False)
    costs=pd.DataFrame({'Durée brute (min)':df.training_s/60,'Hors étapes > 60 s (min)':df.training_without_long_steps_s/60,'Froid (s)':df.cold_s,'Chaud (s)':df.matched_warm_s,'GPU entraînement (Mio)':df.training_mib,'GPU rendu (Mio)':df.inference_mib,'Poids (Mio)':df.size_bytes/2**20})
    st.dataframe(costs.round(2),width='stretch')
    st.caption('La durée brute cumule les mises à jour. La colonne suivante exclut les passages exceptionnellement longs. Les pics mesurent les allocations PyTorch. Les temps à chaud comparent les dix mêmes images.')
    st.subheader('Évolution de la perte',anchor=False)
    curves={n:pd.read_csv(ROOT/'outputs'/n/'training_metrics.csv').set_index('step').loss.rolling(25,min_periods=1).mean() for n in df.index}
    st.line_chart(pd.DataFrame(curves),x_label='Mise à jour',y_label='Erreur moyenne sur 25 étapes')
    st.caption('La perte mesure l’erreur de prédiction du bruit. Les deux expériences du même rang partagent leurs 500 premières étapes.')
    st.header('Sept regards sur un motif',anchor=False)
    i,s=choose_pair('lab')
    st.write(reference('baseline',i,s)['prompt'])
    for j,n in enumerate(['baseline',*results.experiment]):
        if j%4==0:cols=st.columns(4)
        r=reference(n,i,s)
        with cols[j%4]:card(r['path'],'Original' if n=='baseline' else n,'CLIP '+fmt(r['clip_score']))
    st.info('Observation visuelle · Les panneaux de cour sont plus lisibles avec la graine 42. Avec la graine 123, les rendus cadrent souvent les tesselles de près.')
    st.header('Classement et sensibilité',anchor=False)
    scores=pd.read_csv(ROOT/'outputs/evaluation/analyse_sensibilite.csv')
    profile=st.selectbox('Pondération',scores.profil.unique().tolist())
    selected=scores[scores.profil==profile]
    st.dataframe(selected[['rang','experience','score']].rename(columns={'rang':'Position','experience':'Modèle','score':'Score sur 100'}).round(2),hide_index=True,width='stretch')
    st.caption('Le classement et la galerie gardent toutes les configurations, indépendamment des filtres de mesure.')
    with st.expander('Comprendre la pondération'):
        st.image(str(ROOT/'outputs/evaluation/sensibilite.png'))
        st.write('Profil équilibré · 30 % texte, 10 % domaine, 15 % prompts inédits, 15 % diversité, 10 % prudence, 8 % entraînement, 5 % inférence et 7 % taille.')
    st.subheader('Interprétation',anchor=False)
    st.write('E1 combine un CLIP moyen de 29,96, une diversité de 0,136 et un adaptateur de 3,08 Mio. E3 est une alternative plus rapide sur les dix rendus à chaud, avec un CLIP de 31,31 sur les deux textes inédits. Cet échantillon limité ne suffit pas pour conclure à une supériorité générale.')
    st.warning('E6 atteint 0,909 de similarité moyenne avec les photos d’entraînement et 0,094 de diversité. Ces résultats suggèrent un risque de surapprentissage. CLIP ne garantit ni la régularité géométrique ni l’authenticité des motifs.')
