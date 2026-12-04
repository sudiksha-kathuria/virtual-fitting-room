import torch
from sklearn.metrics import confusion_matrix, classification_report

from classifier.classes import CLASSES
from classifier.data import make_loaders
from classifier.model import build_model

WEIGHTS_PATH = "/kaggle/working/category_classifier.pt"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader = make_loaders()
    model = build_model()
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    model = model.to(device)
    model.eval()

    guesses, true_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            out = model(images.to(device)).argmax(dim=1).cpu()
            guesses += out.tolist()
            true_labels += labels.tolist()

    acc = sum(g == l for g, l in zip(guesses, true_labels)) / len(true_labels)
    print("test acc:", acc)
    print(CLASSES)
    print(confusion_matrix(true_labels, guesses))
    print(classification_report(true_labels, guesses, target_names=CLASSES))


if __name__ == "__main__":
    main()