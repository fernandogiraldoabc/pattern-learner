import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

IMG_SIZE = 224
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- A MESMA CLASSE LETTERBOX DO COLAB ---
class Letterbox:
    def __init__(self, size=224, fill_color=(0, 0, 0)):
        self.size = size
        self.fill_color = fill_color

    def __call__(self, img):
        img.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
        new_img = Image.new('RGB', (self.size, self.size), self.fill_color)
        x_offset = (self.size - img.width) // 2
        y_offset = (self.size - img.height) // 2
        new_img.paste(img, (x_offset, y_offset))
        return new_img

_tf = transforms.Compose([
    Letterbox(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
# -----------------------------------------

def load_model(model_path):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def predict_image(model, image: Image.Image):
    img = image.convert('RGB')
    tensor = _tf(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    prob_pos = probs[1].item()
    classe = 'positivo' if prob_pos >= 0.5 else 'negativo'
    return classe, prob_pos