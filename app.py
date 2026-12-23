import streamlit as st
from app_ui.components import sidebar
from app_ui.studio import home,generator,compare
from app_ui.research import experiments,dataset

st.set_page_config(page_title='ZelligeAI · Atelier de motifs',page_icon='✦',layout='wide',initial_sidebar_state='expanded')
pages=(home,generator,compare,experiments,dataset)
pages[sidebar()]()
