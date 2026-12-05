import torch.nn as nn
from torchvision import models

from classifier.classes import CLASSES


def build_model():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(2048, len(CLASSES))
    return model