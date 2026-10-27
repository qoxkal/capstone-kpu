import torch
import torch.nn as nn
import torch.nn.functional as F


class CDBCE(nn.Module):
    """Class-wise Difficulty-Balanced CE (arXiv 2010.01824). ARCE 논문을 못 구했을 때의 대체안.

    w_c = (1 - A_c)^tau,  A_c = validation 클래스별 accuracy(=recall).
    update(class_acc)를 평가 시점마다 호출해서 가중치를 갱신한다.

    * 아래 두 가지는 논문 원문이 아니라 임시 기본값이다 -> 팀 하이퍼파라미터 표와 맞춰야 함
        - 평균 1로 정규화 (normalize=True)
        - 가중치 하한 min_w (A_c=1이면 가중치 0이 되어 그 클래스가 무시되는 것 방지)
    * validation으로 가중치를 만들고 같은 validation으로 best checkpoint도 고르면 정보가 섞인다
      (교수님께 드릴 열린 질문과 동일한 이슈).
    """

    needs_norm_head = False

    def __init__(self, num_classes, tau=1.0, normalize=True, min_w=0.05):
        super().__init__()
        self.tau = tau
        self.normalize = normalize
        self.min_w = min_w
        self.register_buffer("weight", torch.ones(num_classes))

    def update(self, val_metrics):
        a = torch.as_tensor(val_metrics["recall_per_class"], dtype=torch.float32, device=self.weight.device)
        w = torch.clamp((1.0 - a), min=0.0) ** self.tau
        w = torch.clamp(w, min=self.min_w)
        if self.normalize:
            w = w / w.mean()
        self.weight.copy_(w)

    def forward(self, logits, target):
        return F.cross_entropy(logits.float(), target, weight=self.weight)
