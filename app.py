import streamlit as st
from PIL import Image
import pandas as pd
import tempfile
import os

from modules.inference import load_model, predict_image

st.set_page_config(page_title='Pattern Learner', layout='wide')
st.title('Pattern Learner — Análise de Padrão')
st.markdown("Analise um gráfico completo para verificar a presença do padrão de lateralidade.")

# --- Barra Lateral ---
st.sidebar.header('1. Carregar Modelo')
model_file = st.sidebar.file_uploader('Suba o arquivo .pt', type=['pt'])

model = None
if model_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as tmp:
        tmp.write(model_file.read())
        tmp_path = tmp.name
    try:
        model = load_model(tmp_path)
        st.sidebar.success('Modelo carregado com sucesso!')
    except Exception as e:
        st.sidebar.error(f'Erro ao carregar modelo: {e}')
    finally:
        os.unlink(tmp_path)

st.sidebar.header('2. Configurações')
threshold = st.sidebar.slider('Limiar de confiança', 0.5, 0.99, 0.8, 0.01)

# --- Área Principal ---
col1, col2 = st.columns(2)

with col1:
    img_file = st.file_uploader('Suba a imagem do gráfico (Print inteiro)', type=['png', 'jpg', 'jpeg'])

with col2:
    csv_file = st.file_uploader('Opcional: CSV de preços (coluna: close)', type=['csv'])

if img_file and model:
    image = Image.open(img_file).convert('RGB')
    st.image(image, caption='Gráfico enviado', use_column_width=True)

    # Processa o CSV se existir (para mostrar retornos futuros)
    prices_df = None
    if csv_file:
        prices_df = pd.read_csv(csv_file)
        if 'close' not in prices_df.columns:
            st.error('O CSV precisa ter uma coluna chamada "close".')
            prices_df = None

    if st.button('Analisar Padrão'):
        with st.spinner('Analisando o gráfico inteiro...'):
            # A mágica acontece aqui: manda a imagem inteira para o modelo
            classe, prob = predict_image(model, image)
            
            st.markdown("---")
            if classe == 'positivo':
                if prob >= threshold:
                    st.success(f"### ✅ Padrão Detectado! (Confiança: {prob:.2%})")
                    
                    # Se tiver CSV, calcula os retornos hipotéticos para simular o backtest
                    if prices_df is not None and not prices_df.empty:
                        st.markdown("#### Retornos hipotéticos (baseados no CSV)")
                        col_a, col_b, col_c = st.columns(3)
                        
                        def calc_retorno(periodo):
                            if len(prices_df) > periodo:
                                ret = (prices_df['close'].iloc[-1] / prices_df['close'].iloc[-1 - periodo]) - 1
                                return f"{ret * 100:.2f}%"
                            return "N/A"
                            
                        col_a.metric("Retorno em 5 períodos", calc_retorno(5))
                        col_b.metric("Retorno em 10 períodos", calc_retorno(10))
                        col_c.metric("Retorno em 20 períodos", calc_retorno(20))
                else:
                    st.warning(f"⚠️ O modelo encontrou o padrão, mas com baixa confiança ({prob:.2%}). Abaixo do seu limiar de {threshold:.0%}.")
            else:
                st.error(f"### ❌ Padrão Não Detectado. (Confiança de ser positivo: {prob:.2%})")

else:
    if not model:
        st.info('👈 Comece subindo o arquivo do modelo (.pt) na barra lateral.')
    elif not img_file:
        st.info('👈 Suba uma imagem de gráfico para começar a análise.')