import streamlit as st
from PIL import Image, ImageDraw
import pandas as pd
import tempfile
import os

from modules.inference import load_model
from modules.backtest import run_backtest

st.set_page_config(page_title='Pattern Learner', layout='wide')
st.title('Pattern Learner — Detecção de Lateralidade + Backtest')

# Sidebar: carregar modelo
st.sidebar.header('Modelo')
model_file = st.sidebar.file_uploader('Suba o arquivo .pt', type=['pt'])

model = None
if model_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as tmp:
        tmp.write(model_file.read())
        tmp_path = tmp.name
    try:
        model = load_model(tmp_path)
        st.sidebar.success('Modelo carregado.')
    except Exception as e:
        st.sidebar.error(f'Erro ao carregar modelo: {e}')
    finally:
        os.unlink(tmp_path)

# Configurações
st.sidebar.header('Backtest')
threshold = st.sidebar.slider('Limiar de confiança', 0.5, 0.99, 0.8, 0.01)
stride = st.sidebar.slider('Passo da janela (px)', 32, 256, 112, 16)

# Upload da imagem e do CSV
col1, col2 = st.columns(2)
with col1:
    img_file = st.file_uploader('Imagem do gráfico', type=['png', 'jpg', 'jpeg'])
with col2:
    csv_file = st.file_uploader('CSV de preços (coluna: close)', type=['csv'])

if img_file and model:
    image = Image.open(img_file).convert('RGB')
    st.image(image, caption='Gráfico enviado', use_column_width=True)

    prices_df = None
    if csv_file:
        prices_df = pd.read_csv(csv_file)
        if 'close' not in prices_df.columns:
            st.error('O CSV precisa ter uma coluna chamada "close".')
            prices_df = None

    if st.button('Rodar backtest'):
        with st.spinner('Analisando...'):
            df, deteccoes = run_backtest(
                model, image, prices_df if prices_df is not None else pd.DataFrame(),
                threshold=threshold
            )

        # Desenha as detecções na imagem
        img_draw = image.copy()
        draw = ImageDraw.Draw(img_draw)
        for d in deteccoes:
            draw.rectangle([d['x'], d['y'], d['x'] + 224, d['y'] + 224], outline='red', width=3)

        st.image(img_draw, caption='Detecções', use_column_width=True)

        if len(df) > 0:
            st.subheader('Sinais detectados')
            st.dataframe(df)
        else:
            st.warning('Nenhuma detecção acima do limiar.')
else:
    st.info('Suba o modelo .pt na barra lateral e uma imagem para começar.')