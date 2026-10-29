"""PathMNIST-224 (TUM 희소) + ResNet-18 loss balancing 실험.

공통 설정(팀 문서): AdamW(wd 1e-4), lr 1e-3 (pretrained: backbone 1e-4 / head 1e-3), cosine(min 1e-6),
batch 32, 3000 update, 100 update마다 validation, best = validation Macro-F1, seed 11/22/33/44/55.
Test는 학습이 끝난 뒤 best checkpoint로 한 번만 평가한다 (--skip_test로 생략 가능).

예) python train.py --loss ce --cond tum_0050 --seed 11
    python train.py --loss ce --fake_data --steps 40 --eval_every 20 --img_size 64   # 코드 점검용
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from common.data import (CLASS_NAMES, NUM_CLASSES, TUM, class_counts, fake_condition, load_condition,
                         prepare_batch)
from common.metrics import compute_metrics
from common.model import build_model
from losses import ARCE_MODES, LOSS_NAMES, build_loss

CONDITIONS = ["balanced_1000", "tum_0500", "tum_0200", "tum_0100", "tum_0050", "tum_0010"]


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--loss", required=True, choices=LOSS_NAMES)
    p.add_argument("--cond", default="tum_0050", choices=CONDITIONS)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--data_root", default=None, help="기본: /local_datasets/$USER/pathmnist224_TUM_seed11")
    p.add_argument("--fake_data", action="store_true")
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--pretrained", action="store_true", help="ImageNet pretrain (B2)")
    p.add_argument("--aug", choices=["basic", "none"], default="basic", help="basic=B1/B2, none=B0")
    # 공통 학습 설정 (팀 문서 값)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--eval_bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone_lr", type=float, default=1e-4, help="--pretrained일 때 backbone lr")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--eval_every", type=int, default=100)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--skip_test", action="store_true", help="하이퍼파라미터 튜닝 중에는 test를 보지 않는다")
    p.add_argument("--workers", type=int, default=8)
    # 방법별 하이퍼파라미터
    p.add_argument("--ldam_max_m", type=float, default=0.5)
    p.add_argument("--ldam_s", type=float, default=30.0)
    p.add_argument("--drw_beta", type=float, default=0.9999)
    p.add_argument("--drw_frac", type=float, default=0.8, help="전체 step의 이 비율 이후 DRW 시작")
    p.add_argument("--cdb_tau", type=float, default=1.0)
    p.add_argument("--arce_mode", choices=ARCE_MODES, default="full")
    p.add_argument("--arce_f1_floor", type=float, default=0.01)
    p.add_argument("--out", default="results")
    # 팀원(PCGrad) 프로토콜 맞추기용 옵션
    p.add_argument("--epochs", type=int, default=0, help=">0이면 epoch 기준 학습: steps=epochs*(n//bs), 매 epoch val")
    p.add_argument("--keep_last", action="store_true",
                   help="epoch 모드에서 마지막 덜 찬 배치도 사용 (예전 동작, steps=epochs*ceil(n/bs)). 기본은 팀 공통처럼 버림")
    p.add_argument("--warmup_steps", type=int, default=0, help="선형 warmup step 수, 이후 cosine")
    p.add_argument("--rot90", action="store_true", help="학습 증강에 0/90/180/270도 무작위 회전 추가")
    p.add_argument("--amp_dtype", choices=["bf16", "fp16"], default="bf16", help="fp16이면 GradScaler 사용")
    p.add_argument("--tag", default="", help="결과 폴더 이름 (기본: scratch_basic 등 자동)")
    p.add_argument("--feedback_val_per_class", type=int, default=0,
                   help=">0이면 ARCE/CDB 피드백에는 val 중 클래스당 이만큼만 쓴다 (모델 선택은 전체 val)")
    p.add_argument("--save_logits", action="store_true",
                   help="best 모델의 val/test logits(배율 적용 후)를 seed*.npz로 저장 (ECE·사후 Logit Adjustment 분석용)")
    p.add_argument("--cos_head", action="store_true",
                   help="CE/ARCE에도 LDAM과 같은 cosine 분류기(NormedLinear) 사용, logit x ldam_s 후 loss (head 통제 실험)")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def collect_logits(model, X, args, device, amp, prob_scale, adt=torch.bfloat16):
    """배율(prob_scale)을 곱한 logits를 numpy로 모은다 (softmax에 바로 넣을 수 있는 값)."""
    model.eval()
    out = []
    for i in range(0, len(X), args.eval_bs):
        xb = prepare_batch(X[i:i + args.eval_bs], args.img_size, device, augment=False)
        with torch.autocast(device_type=device.type, dtype=adt, enabled=amp):
            out.append((model(xb).float() * prob_scale).cpu())
    model.train()
    return torch.cat(out).numpy()


@torch.no_grad()
def evaluate(model, X, Y, args, device, amp, prob_scale, full=False, adt=torch.bfloat16):
    model.eval()
    preds, probs = [], []
    for i in range(0, len(X), args.eval_bs):
        xb = prepare_batch(X[i:i + args.eval_bs], args.img_size, device, augment=False)
        with torch.autocast(device_type=device.type, dtype=adt, enabled=amp):
            logits = model(xb)
        logits = logits.float()
        preds.append(logits.argmax(1))
        probs.append(torch.softmax(logits * prob_scale, dim=1))
    model.train()
    pred = torch.cat(preds).cpu().numpy()
    prob = torch.cat(probs).cpu().numpy()
    return compute_metrics(Y.cpu().numpy(), pred, prob, NUM_CLASSES, full=full)


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (device.type == "cuda") and not args.no_amp
    adt = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp and args.amp_dtype == "fp16"))

    t0 = time.time()
    if args.fake_data:
        data = fake_condition(device)
    else:
        root = args.data_root or os.path.join("/local_datasets", os.environ.get("USER", ""), "pathmnist224_TUM_seed11")
        data = load_condition(root, args.cond, device, args.workers)
    Xtr, Ytr = data["train"]
    Xva, Yva = data["val"]
    Xfb, Yfb = Xva, Yva                       # ARCE/CDB 피드백용 val (기본: 전체 val)
    if args.feedback_val_per_class > 0:
        g_fb = np.random.RandomState(1000 + args.seed)
        yv = Yva.cpu().numpy()
        pick = np.concatenate([g_fb.choice(np.where(yv == c)[0], min(args.feedback_val_per_class, (yv == c).sum()),
                                           replace=False) for c in range(NUM_CLASSES)])
        pick = torch.as_tensor(np.sort(pick), device=Yva.device)
        Xfb, Yfb = Xva[pick], Yva[pick]
        print(f"[feedback val] 클래스당 {args.feedback_val_per_class}장, 총 {len(Yfb)}장 (모델 선택은 전체 val {len(Yva)}장)", flush=True)
    Xte, Yte = data["test"]
    cls_num = class_counts(Ytr)
    print(f"[data] cond={args.cond} train={len(Ytr)} val={len(Yva)} test={len(Yte)} "
          f"counts={dict(zip(CLASS_NAMES, cls_num))}  ({time.time() - t0:.0f}s)", flush=True)

    if args.epochs > 0:   # epoch 기준: 기본은 마지막 덜 찬 배치를 버림(현아 코드와 같음), 매 epoch 끝에 val
        spe = math.ceil(len(Ytr) / args.bs) if args.keep_last else len(Ytr) // args.bs
        args.steps = args.epochs * spe
        args.eval_every = spe
        print(f"[epoch mode] {args.epochs} epochs x {spe} steps = {args.steps} updates, val every epoch", flush=True)
    loss_fn = build_loss(args.loss, cls_num, args).to(device)
    # cos_head: LDAM이 아닌 loss에 cosine 분류기를 붙이고, LDAM과 같은 배율 s로 logit을 키워 loss에 넣는다
    cos_scale = args.ldam_s if (args.cos_head and not loss_fn.needs_norm_head) else 1.0
    model = build_model(NUM_CLASSES, norm_head=(loss_fn.needs_norm_head or args.cos_head),
                        pretrained=args.pretrained).to(device)
    if args.pretrained:   # B2: backbone 1e-4, 분류기 1e-3
        head = list(model.fc.parameters())
        head_ids = {id(p) for p in head}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        opt = torch.optim.AdamW([{"params": backbone, "lr": args.backbone_lr},
                                 {"params": head, "lr": args.lr}], weight_decay=args.wd)
    else:                 # B0/B1: 전체 1e-3
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    min_ratio = args.min_lr / args.lr
    def lr_lambda(k):   # 선형 warmup -> cosine (warmup 0이면 기존 CosineAnnealing과 동일)
        if k < args.warmup_steps:
            return (k + 1) / args.warmup_steps
        p = (k - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    drw_step = int(args.steps * args.drw_frac)
    prob_scale = float(getattr(loss_fn, "s", 1.0)) * cos_scale   # cosine logit x s 로 softmax

    g = torch.Generator().manual_seed(args.seed)
    n = len(Ytr)
    history, best, best_state = [], {"val_macro_f1": -1.0}, None
    step, t0 = 0, time.time()
    loss_sum, loss_cnt = 0.0, 0
    model.train()
    while step < args.steps:
        perm = torch.randperm(n, generator=g)
        last = n if (args.epochs > 0 and args.keep_last) else n - args.bs + 1   # 매 epoch 새로 섞은 뒤 끝을 버림
        for i in range(0, last, args.bs):
            idx = perm[i:i + args.bs].to(device)
            xb = prepare_batch(Xtr[idx], args.img_size, device, augment=(args.aug == "basic"), rot90=args.rot90)
            yb = Ytr[idx]
            with torch.autocast(device_type=device.type, dtype=adt, enabled=amp):
                logits = model(xb)
            loss = loss_fn(logits.float() * cos_scale if cos_scale != 1.0 else logits, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            loss_sum += loss.item()
            loss_cnt += 1

            if step == drw_step and hasattr(loss_fn, "enable_drw"):
                loss_fn.enable_drw()
                print(f"[step {step}] DRW on", flush=True)
            if step % 500 == 0:
                print(f"[step {step}/{args.steps}] loss={loss.item():.4f} {time.time() - t0:.0f}s", flush=True)

            if step % args.eval_every == 0 or step == args.steps:
                va = evaluate(model, Xva, Yva, args, device, amp, prob_scale, adt=adt)
                rec = {"step": step, "train_loss": loss_sum / max(loss_cnt, 1), "val": va}
                loss_sum, loss_cnt = 0.0, 0
                if hasattr(loss_fn, "update"):          # ARCE/CDB: val 결과로 다음 구간 가중치 갱신
                    loss_fn.update(va if Xfb is Xva else
                                   evaluate(model, Xfb, Yfb, args, device, amp, prob_scale, adt=adt))
                if hasattr(loss_fn, "summary"):         # ARCE: gamma 최소/최대/평균 기록
                    rec["loss_state"] = loss_fn.summary()
                history.append(rec)
                if va["macro_f1"] > best["val_macro_f1"]:
                    best = {"val_macro_f1": va["macro_f1"], "step": step, "val": va}
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if step % 500 == 0 or step == args.steps or args.loss == "arce":   # ARCE는 gamma 확인용으로 매번 출력
                    print(f"[eval {step}] val macroF1={va['macro_f1']:.4f} TUM F1={va['f1_per_class'][TUM]:.3f} "
                          f"TUM recall={va['recall_per_class'][TUM]:.3f} (best {best['val_macro_f1']:.4f}@{best['step']})",
                          flush=True)
                    if "loss_state" in rec:
                        st = rec["loss_state"]
                        print(f"           ARCE e={st['e']}/{st['E']} beta={st['beta']} gamma min/mean/max="
                              f"{st['gamma_min']:.4f}/{st['gamma_mean']:.4f}/{st['gamma_max']:.4f} "
                              f"TUM gamma={st['gamma'][TUM]:.4f}", flush=True)
            if step >= args.steps:
                break

    if not args.skip_test:
        model.load_state_dict(best_state)
        best["test"] = evaluate(model, Xte, Yte, args, device, amp, prob_scale, full=True, adt=adt)
        te = best["test"]
        if args.save_logits:   # best 모델의 val/test logits 저장 (분석용)
            logit_pack = {"val_logits": collect_logits(model, Xva, args, device, amp, prob_scale, adt),
                          "val_y": Yva.cpu().numpy(),
                          "test_logits": collect_logits(model, Xte, args, device, amp, prob_scale, adt),
                          "test_y": Yte.cpu().numpy(), "cls_num": np.array(cls_num)}
        print(f"[test @best-val step {best['step']}] macroF1={te['macro_f1']:.4f} AUROC={te['macro_auroc']:.4f} "
              f"TUM F1={te['f1_per_class'][TUM]:.3f} TUM recall={te['recall_per_class'][TUM]:.3f}", flush=True)

    tag = args.tag or f"{'imagenet' if args.pretrained else 'scratch'}_{args.aug}"
    if args.fake_data:   # 점검용 가짜 데이터 결과가 진짜 결과를 덮어쓰지 않도록
        tag = "_fake_" + tag
    name = args.loss if (args.loss != "arce" or args.arce_mode == "full") else f"arce-{args.arce_mode}"
    if args.cos_head and args.loss not in ("ldam", "ldam_drw"):
        name += "-cos"
    if args.feedback_val_per_class > 0:
        name += f"-fb{args.feedback_val_per_class}"
    d = os.path.join(args.out, tag, args.cond, name)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump({"args": vars(args), "cls_num": cls_num, "best": best, "history": history}, f, indent=1)
    if args.save_logits and not args.skip_test:
        np.savez_compressed(os.path.join(d, f"seed{args.seed}.npz"), **logit_pack)
    print(f"[done] saved {path}", flush=True)


if __name__ == "__main__":
    main()
