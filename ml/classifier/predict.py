import sys
import torch
from PIL import Image

from classifier.classes import CLASSES
from classifier.data import eval_tf
from classifier.model import build_model

WEIGHTS_PATH = "category_classifier.pt"


def main(paths):
    model = build_model()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()

    for path in paths:
        image = Image.open(path).convert("RGB")
        x = eval_tf(image).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        best = probs.argmax().item()
        print(path, "->", CLASSES[best], f"{probs[best].item():.0%}")


if __name__ == "__main__":
    main(sys.argv[1:])