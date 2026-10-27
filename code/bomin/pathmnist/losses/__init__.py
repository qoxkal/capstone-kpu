import torch.nn as nn
import torch.nn.functional as F

from .arce import ARCE_MODES, ARCELoss
from .cdb import CDBCE
from .ldam import LDAMLoss


class PlainCE(nn.Module):
    """공통 baseline (class weight 없음)."""

    needs_norm_head = False

    def forward(self, logits, target):
        return F.cross_entropy(logits.float(), target)


# 본 실험 대상: ce, ldam_drw, arce  (ldam, cdb_ce는 참고용으로만 남겨 둠)
LOSS_NAMES = ["ce", "ldam_drw", "arce", "ldam", "cdb_ce"]


def build_loss(name, cls_num_list, args):
    c = len(cls_num_list)
    if name == "ce":
        return PlainCE()
    if name == "ldam":
        return LDAMLoss(cls_num_list, max_m=args.ldam_max_m, s=args.ldam_s, use_drw=False)
    if name == "ldam_drw":
        return LDAMLoss(cls_num_list, max_m=args.ldam_max_m, s=args.ldam_s,
                        beta=args.drw_beta, use_drw=True)
    if name == "arce":
        return ARCELoss(cls_num_list, total_evals=args.steps // args.eval_every,
                        mode=args.arce_mode, f1_floor=args.arce_f1_floor)
    if name == "cdb_ce":
        return CDBCE(c, tau=args.cdb_tau)
    raise ValueError(f"unknown loss: {name}")
