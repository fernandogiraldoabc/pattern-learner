import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

IMG_SIZE = 224
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model(model_path):
    """Carrega o classificador ResNet18 treinado no Colab."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def predict_image(model, image: Image.Image):
    """Retorna (classe, probabilidade) para uma imagem PIL.
    Classe 0 = negativo, 1 = positivo (ordem alfabética do ImageFolder).
    """
    img = image.convert('RGB')
    tensor = _tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    prob_pos = probs[1].item()
    classe = 'positivo' if prob_pos >= 0.5 else 'negativo'
    return classe, prob_pos