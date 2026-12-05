import torch
import torch.nn as nn

from classifier.data import make_loaders
from classifier.model import build_model

SAVE_PATH = "/kaggle/working/category_classifier.pt"
EPOCHS = 15


def accuracy(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            guesses = model(images).argmax(dim=1)
            correct += (guesses == labels).sum().item()
            total += len(labels)
    return correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)

    train_loader, val_loader, _ = make_loaders()
    model = build_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = loss_fn(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        val_acc = accuracy(model, val_loader, device)
        print("epoch", epoch, "val acc", val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print("  -> best so far, saved")

    print("training done, best val acc:", best_val_acc)


if __name__ == "__main__":
    main()