import pandas as pd
from PIL import Image
from modules.inference import predict_image

def sliding_window_predict(model, image, window_size=224, stride=112, threshold=0.8):
    w, h = image.size
    deteccoes = []
    
    # Se a imagem for menor que a janela, analisa ela inteira
    if w < window_size or h < window_size:
        classe, prob_pos, _, _ = predict_image(model, image)
        if classe == 'positivo' and prob_pos >= threshold:
            deteccoes.append({'x': 0, 'y': 0, 'w': w, 'h': h, 'prob': prob_pos})
        return deteccoes

    for y in range(0, max(1, h - window_size + 1), stride):
        for x in range(0, max(1, w - window_size + 1), stride):
            janela = image.crop((x, y, x + window_size, y + window_size))
            
            # AQUI ESTAVA O ERRO: Agora recebemos os 4 valores e ignoramos os que não precisamos com "_"
            classe, prob_pos, _, _ = predict_image(model, janela)
            
            if classe == 'positivo' and prob_pos >= threshold:
                deteccoes.append({'x': x, 'y': y, 'w': window_size, 'h': window_size, 'prob': prob_pos})
                
    return deteccoes