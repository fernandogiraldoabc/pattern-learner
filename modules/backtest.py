import pandas as pd
from PIL import Image
from modules.inference import predict_image


def sliding_window_predict(model, image: Image.Image, window_size=224, stride=112, threshold=0.8):
    """Passa uma janela deslizante pela imagem e retorna detecções acima do limiar."""
    w, h = image.size
    deteccoes = []
    for y in range(0, max(1, h - window_size + 1), stride):
        for x in range(0, max(1, w - window_size + 1), stride):
            janela = image.crop((x, y, x + window_size, y + window_size))
            classe, prob = predict_image(model, janela)
            if classe == 'positivo' and prob >= threshold:
                deteccoes.append({'x': x, 'y': y, 'prob': prob})
    return deteccoes


def run_backtest(model, image, prices_df, threshold=0.8, forward_periods=(5, 10, 20)):
    """Executa detecções e calcula retornos hipotéticos com base no CSV de preços."""
    deteccoes = sliding_window_predict(model, image, threshold=threshold)

    resultados = []
    for d in deteccoes:
        linha = {'x': d['x'], 'y': d['y'], 'prob': round(d['prob'], 4)}
        for p in forward_periods:
            if len(prices_df) > p:
                retorno = (prices_df['close'].iloc[-1] / prices_df['close'].iloc[-1 - p]) - 1
                linha[f'retorno_{p}'] = round(retorno * 100, 2)
            else:
                linha[f'retorno_{p}'] = None
        resultados.append(linha)

    df = pd.DataFrame(resultados)
    return df, deteccoes