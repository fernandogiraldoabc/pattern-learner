import streamlit as st
from PIL import Image, ImageDraw
import pandas as pd
import tempfile
import os
import matplotlib.pyplot as plt
import numpy as np

from modules.inference import load_model, predict_image
from modules.backtest import sliding_window_predict

st.set_page_config(page_title='Pattern Learner', layout='wide')
st.title('Pattern Learner — Detecção de Lateralidade')
st.markdown("O app varre a imagem em busca de faixas de lateralidade.")

# --- BARRA LATERAL ---
st.sidebar.header('1. Carregar Modelo')
model_file = st.sidebar.file_uploader('Suba o arquivo .pt', type=['pt'])

model = None
if model_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as tmp:
        tmp.write(model_file.read())
        tmp_path = tmp.name
    try:
        model = load_model(tmp_path)
        st.sidebar.success('Modelo carregado!')
    except Exception as e:
        st.sidebar.error(f'Erro: {e}')
    finally:
        os.unlink(tmp_path)

st.sidebar.header('2. Configurações da Janela')
threshold = st.sidebar.slider('Limiar de confiança', 0.5, 0.99, 0.8, 0.01)
window_size = st.sidebar.slider('Tamanho da janela (px)', 112, 448, 224, 32)
stride = st.sidebar.slider('Passo da janela (px)', 32, 256, 112, 16)

# --- UPLOADS ---
col1, col2 = st.columns(2)
with col1:
    img_file = st.file_uploader('Imagem do gráfico (Mista)', type=['png', 'jpg', 'jpeg'])
with col2:
    csv_file = st.file_uploader('Opcional: CSV de preços (coluna: close)', type=['csv'])

if img_file and model:
    image = Image.open(img_file).convert('RGB')
    st.image(image, caption='Gráfico enviado', use_column_width=True)

    prices_df = None
    if csv_file:
        prices_df = pd.read_csv(csv_file)
        if 'close' not in prices_df.columns:
            st.error('O CSV precisa ter uma coluna chamada "close".')
            prices_df = None

    if st.button('🔍 Mapear Lateralidade', type='primary'):
        with st.spinner('Varrendo a imagem em busca de padrões...'):
            
            # Usa a janela deslizante
            deteccoes = sliding_window_predict(
                model, image, window_size=window_size, stride=stride, threshold=threshold
            )

            st.markdown("---")
            
            # Desenha os retângulos na imagem original
            img_draw = image.copy()
            draw = ImageDraw.Draw(img_draw)
            for d in deteccoes:
                draw.rectangle([d['x'], d['y'], d['x'] + d['w'], d['y'] + d['h']], outline='red', width=4)

            st.subheader("Auditoria Visual")
            st.image(img_draw, caption='Áreas detectadas como lateralidade (em vermelho)', use_column_width=True)

            if len(deteccoes) > 0:
                st.success(f"Encontramos {len(deteccoes)} área(s) com o padrão.")
                
                # Mostra a primeira detecção como amostra de auditoria (Gráfico de Barras)
                primeira = deteccoes[0]
                janela_original = image.crop((primeira['x'], primeira['y'], primeira['x'] + primeira['w'], primeira['y'] + primeira['h']))
                classe, prob_pos, prob_neg, img_processada = predict_image(model, janela_original)
                
                st.markdown("#### Auditoria da 1ª Detecção")
                col_a, col_b = st.columns(2)
                with col_a:
                    st.image(img_processada, caption='Como a IA viu o recorte', width=200)
                with col_b:
                    fig, ax = plt.subplots(figsize=(4, 2))
                    ax.bar(['Tendência', 'Lateral'], [prob_neg, prob_pos], color=['#ff9999', '#66b3ff'])
                    ax.set_ylim(0, 1)
                    st.pyplot(fig)

                # Tabela de resultados
                st.markdown("#### Todas as detecções")
                df = pd.DataFrame(deteccoes)
                df['prob'] = df['prob'].round(4)
                st.dataframe(df)
                
                if prices_df is not None and not prices_df.empty:
                    st.markdown("#### Retornos hipotéticos (baseados no CSV)")
                    col_r1, col_r2, col_r3 = st.columns(3)
                    def calc_retorno(periodo):
                        if len(prices_df) > periodo:
                            ret = (prices_df['close'].iloc[-1] / prices_df['close'].iloc[-1 - periodo]) - 1
                            return f"{ret * 100:.2f}%"
                        return "N/A"
                    col_r1.metric("Retorno em 5 períodos", calc_retorno(5))
                    col_r2.metric("Retorno em 10 períodos", calc_retorno(10))
                    col_r3.metric("Retorno em 20 períodos", calc_retorno(20))
            else:
                st.warning('Nenhuma detecção acima do limiar configurado. Tente baixar o limiar (ex: 0.5) ou ajustar o tamanho da janela.')
else:
    if not model:
        st.info('👈 Suba o modelo .pt na barra lateral.')
    elif not img_file:
        st.info('👈 Suba uma imagem de gráfico para começar.')