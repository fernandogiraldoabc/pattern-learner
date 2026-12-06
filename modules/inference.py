import pandas as pd
from PIL import Image
from modules.inference import predict_image

def sliding_window_predict(model, image, window_size=224, stride=112, threshold=0.8):
    w, h = image.size
    deteccoes = []
    
    # Se a imagem for pequena, analisa ela toda
    if w <= window_size and h <= window_size:
        classe, prob_pos, _, _ = predict_image(model, image)
        if classe == 'positivo' and prob_pos >= threshold:
            deteccoes.append({'x': 0, 'y': 0, 'w': w, 'h': h, 'prob': prob_pos})
        return deteccoes

    # Varre a imagem recortando quadrados de 224x224
    for y in range(0, max(1, h - window_size + 1), stride):
        for x in range(0, max(1, w - window_size + 1), stride):
            # 1. Corta o quadradinho da imagem original
            janela = image.crop((x, y, x + window_size, y + window_size))
            
            # 2. O predict_image cuida de aplicar o Letterbox e classificar
            classe, prob_pos, _, _ = predict_image(model, janela)
            
            if classe == 'positivo' and prob_pos >= threshold:
                deteccoes.append({'x': x, 'y': y, 'w': window_size, 'h': window_size, 'prob': prob_pos})
                
    return deteccoes

def run_backtest(model, image, prices_df, threshold=0.8, forward_periods=(5, 10, 20), window_size=224, stride=112):
    deteccoes = sliding_window_predict(model, image, window_size=window_size, stride=stride, threshold=threshold)
    
    resultados = []
    for d in deteccoes:
        linha = {'x': d['x'], 'y': d['y'], 'prob': round(d['prob'], 4)}
        for p in forward_periods:
            if not prices_df.empty and len(prices_df) > p:
                retorno = (prices_df['close'].iloc[-1] / prices_df['close'].iloc[-1 - p]) - 1
                linha[f'retorno_{p}'] = round(retorno * 100, 2)
            else:
                linha[f'retorno_{p}'] = None
        resultados.append(linha)

    return pd.DataFrame(resultados), deteccoes