import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class NormedLinear(nn.Module):
    """LDAM 논문(Cao et al., 2019)이 쓰는 cosine 분류기. 출력 = cos(feature, class weight) in [-1,1]."""

    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.01)

    def forward(self, x):
        # s=30을 곱하기 전의 cosine 값이라 bf16이면 오차가 커진다 -> 이 층만 float32로 계산
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(F.normalize(x.float(), dim=1), F.normalize(self.weight.float(), dim=1))


def build_model(num_classes, norm_head=False, pretrained=False):
    if pretrained:  # B2/B3 축 (ImageNet pretrain). 가중치 다운로드에 인터넷이 필요하다.
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    else:           # B1 축 (scratch)
        m = torchvision.models.resnet18(weights=None)
    in_f = m.fc.in_features
    m.fc = NormedLinear(in_f, num_classes) if norm_head else nn.Linear(in_f, num_classes)
    return m
