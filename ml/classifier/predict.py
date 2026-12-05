import sys
import torch
from PIL import Image, ImageOps

from classifier.classes import CLASSES
from classifier.data import eval_tf
from classifier.model import build_model

WEIGHTS_PATH = "category_classifier.pt"


def main(paths):
    model = build_model()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()

    for path in paths:
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
        white = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(white, image).convert("RGB")
        print(path, image.size)
        x = eval_tf(image).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
        best = probs.argmax().item()
        top3 = probs.topk(3)
        guesses = ", ".join(f"{CLASSES[i]} {p:.0%}" for p, i in zip(top3.values.tolist(), top3.indices.tolist()))
        print(path, "->", guesses)


if __name__ == "__main__":
    main(sys.argv[1:])