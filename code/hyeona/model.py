import torch.nn as nn
import torchvision.models as models

def get_model(num_classes=7):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m
