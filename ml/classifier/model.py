import torch.nn as nn
from torchvision import models

from classifier.classes import CLASSES


def build_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(512, len(CLASSES))
    return model