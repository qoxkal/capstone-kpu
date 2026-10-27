"""train_path_v4.py 에 점수(logit)와 특징(마지막 층 직전 512차원) 저장을 더한 버전 (v4는 그대로 둠).
  - feat/*.npz 에 검증 최고 시점 모델의 train/val/test 특징과 val/test 점수, 마지막 층 가중치(fc_weight, fc_bias), 정답 라벨을 저장
    (train 특징은 증강 없이 뽑음, 모두 학습에 쓰인 순서 그대로가 아니라 데이터 파일 순서)
    -> CE 점수에 TUM 상수를 더하며 Recall/Precision 곡선 그리기, 특징 고정 후 마지막 층 재학습 같은 분석용
  - 학습 과정과 결과 CSV는 v4와 똑같다 (저장 단계만 추가)

(아래는 v4 설명)
train_path_v3.py 에 테스트 이미지별 예측 저장을 더한 버전 (v3는 그대로 둠).
  - cm/*.npz 안에 y_true, pred_best, pred_last (테스트 7180장 순서 그대로)를 함께 저장
    -> 같은 이미지에서 CE와 CB의 정오답을 짝지어 비교(McNemar, 부트스트랩) 가능

(아래는 v3 설명)
train_path_v2.py 에 다음을 더한 버전 (v2는 그대로 둠).
  - 검증 TUM Recall 기록: 검증 최고(macro-F1) 시점의 값(val_tum_recall), 마지막 epoch 값(last_val_*), 최고 시점 step(best_step)
  - 테스트 혼동행렬(9x9)을 cm/ 폴더에 npz로 저장 (best-val 시점, 마지막 시점)
  - 선택 기준(하이퍼파라미터)은 검증 값만 쓸 것. 테스트 열은 보고용.

(아래는 v2 설명)
train_path.py 의 확장판 (기존 파일은 그대로 두고 이 파일을 새로 추가해서 씀).

기본값으로 실행하면 기존 train_path.py와 같은 설정(Adam, lr 1e-3, 증강/스케줄러/AMP 없음, 3000 update)이다.
옵션을 주면 철민 님 설정(AdamW lr 3e-4 wd 1e-4, 반전+90도 회전, warmup 200 step 후 cosine, AMP, batch 64, 30 epoch)을 재현할 수 있다.

추가된 것
  --opt adam|adamw, --wd           optimizer 선택, weight decay
  --sched none|cosine_warmup       step 단위 스케줄러, --warmup (기본 200 step)
  --aug none|flip_rot              좌우/상하 반전(각 0.5) + 0/90/180/270도 회전 중 하나, 학습에만 적용
  --amp                            fp16 혼합 정밀도 + GradScaler (GPU에서만 켜짐)
  --epochs N                       주면 --updates 대신 N epoch 만큼 학습 (epoch당 step = 학습 장수 // batch)
  --check_every 0                  epoch마다 검증 (--epochs 와 함께 쓸 때)
결과 CSV에는 기존 열 뒤에 마지막 시점 모델의 테스트 결과(last_*)와 설정 열이 추가된다.
"""
import argparse
import csv
import os
import copy
import math
import numpy as np
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
from dataset_path import load_split, get_class_counts, NUM_CLASSES, TUM, MEAN, STD
from model import get_model
from losses import get_loss_fn


def to_input(xb, device):
    """uint8 (B,224,224,3) -> 정규화된 float (B,3,224,224)"""
    xb = xb.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (xb - mean) / std


def augment_flip_rot(xb, gen):
    """학습 batch에만 적용. 이미지마다 독립적으로
    좌우 반전 p=0.5, 상하 반전 p=0.5, 0/90/180/270도 회전 중 하나를 균등 선택한다.
    xb: (B,3,H,W) 이고 H==W 여야 한다 (224x224 이므로 90도 회전해도 크기가 같다)."""
    b = xb.shape[0]
    dev = xb.device
    hflip = (torch.rand(b, generator=gen, device='cpu') < 0.5).to(dev)
    vflip = (torch.rand(b, generator=gen, device='cpu') < 0.5).to(dev)
    rot = torch.randint(0, 4, (b,), generator=gen, device='cpu').to(dev)
    xb = torch.where(hflip.view(-1, 1, 1, 1), xb.flip(3), xb)
    xb = torch.where(vflip.view(-1, 1, 1, 1), xb.flip(2), xb)
    out = xb.clone()
    for k in (1, 2, 3):
        m = rot == k
        if m.any():
            out[m] = torch.rot90(xb[m], k, dims=(2, 3))
    return out


def evaluate(model, x, y, device, use_amp=False, bs=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                out = model(to_input(x[i:i + bs], device))
            preds.append(out.float().argmax(dim=1).cpu().numpy())
    preds = np.concatenate(preds)
    labels = y.numpy()
    acc = (preds == labels).mean()
    macro_f1 = f1_score(labels, preds, average='macro', labels=list(range(NUM_CLASSES)), zero_division=0)
    return acc, macro_f1, labels, preds


def get_final_linear(model):
    """모델 안의 마지막 nn.Linear (ResNet-18이면 fc). 이 층의 입력이 '특징'이다."""
    last = None
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            last = m
    return last


def extract(model, x, device, use_amp=False, bs=256):
    """증강 없이 한 번 통과시켜 (점수 logit (N,9), 마지막 층 직전 특징 (N,512)) 를 돌려준다."""
    lin = get_final_linear(model)
    store = []
    handle = lin.register_forward_pre_hook(lambda m, inp: store.append(inp[0].detach().float().cpu()))
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
                out = model(to_input(x[i:i + bs], device))
            logits.append(out.float().cpu())
    handle.remove()
    return torch.cat(logits).numpy(), torch.cat(store).numpy()


def batch_stream(n, bs, gen):
    """매 epoch마다 섞어서 batch 인덱스를 끝없이 내보냄 (마지막 모자란 batch는 버림)"""
    while True:
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - bs + 1, bs):
            yield perm[i:i + bs]


def lr_factor(step, total, warmup):
    """step: 0부터 시작하는 update 번호. warmup 동안 선형 증가, 이후 cosine 으로 마지막 step에 0"""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def class_metrics(y_true, y_pred):
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0)
    others = [c for c in range(NUM_CLASSES) if c != TUM]
    return prec, rec, f1, float(np.mean(rec[others]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--loss', choices=['ce', 'wce', 'cb', 'focal', 'cbfocal'], default='ce')
    parser.add_argument('--cond', type=str, default='balanced_1000',
                        help='balanced_1000, tum_0500, tum_0200, tum_0100, tum_0050')
    parser.add_argument('--updates', type=int, default=3000)
    parser.add_argument('--epochs', type=int, default=0, help='0이면 --updates 사용')
    parser.add_argument('--check_every', type=int, default=100, help='0이면 epoch마다')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--opt', choices=['adam', 'adamw'], default='adam')
    parser.add_argument('--wd', type=float, default=0.0)
    parser.add_argument('--sched', choices=['none', 'cosine_warmup'], default='none')
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--aug', choices=['none', 'flip_rot'], default='none')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--beta', type=float, default=0.9999)
    parser.add_argument('--gamma', type=float, default=2.0)
    parser.add_argument('--out', type=str, default='results_path_v5.csv')
    parser.add_argument('--cm_dir', type=str, default='cm')
    parser.add_argument('--feat_dir', type=str, default='feat')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    aug_gen = torch.Generator().manual_seed(args.seed + 1000)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    use_amp = bool(args.amp and device == 'cuda')
    print(f"[loss={args.loss} cond={args.cond} seed={args.seed}] device={device} amp={use_amp}", flush=True)

    # val/test는 모든 조건에서 같으므로 balanced_1000 것을 공유
    x_tr, y_tr = load_split(args.cond, 'train')
    x_va, y_va = load_split('balanced_1000', 'val')
    x_te, y_te = load_split('balanced_1000', 'test')
    x_tr, y_tr = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    x_va, y_va = torch.from_numpy(x_va), torch.from_numpy(y_va)
    x_te, y_te = torch.from_numpy(x_te), torch.from_numpy(y_te)

    class_counts = get_class_counts(y_tr.numpy())
    steps_per_epoch = len(y_tr) // args.batch_size
    total_updates = args.epochs * steps_per_epoch if args.epochs > 0 else args.updates
    check_every = args.check_every if args.check_every > 0 else steps_per_epoch
    print("Train size:", len(y_tr), "| class_counts:", class_counts, "| val:", len(y_va), "| test:", len(y_te), flush=True)
    print(f"steps/epoch={steps_per_epoch} total_updates={total_updates} check_every={check_every} "
          f"opt={args.opt} lr={args.lr} wd={args.wd} sched={args.sched} aug={args.aug} bs={args.batch_size}", flush=True)

    model = get_model(num_classes=NUM_CLASSES).to(device)
    if args.loss == 'wce':
        # Weighted CE: 클래스 c의 가중치 w_c ∝ n_c^(-p). p = --beta 값 (1.0 = 역빈도, 0.5 = 제곱근 역빈도).
        # 학습 샘플 평균 가중치가 1이 되도록 정규화(손실 크기를 CE와 비슷하게 유지).
        cc = np.asarray(class_counts, dtype=np.float64)
        w = np.power(cc, -float(args.beta))
        w = w / (w * cc).sum() * cc.sum()
        print("wce weights:", np.round(w, 4).tolist(), "| TUM/other ratio:", round(float(w[TUM] / np.median(np.delete(w, TUM))), 2), flush=True)
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))
    else:
        criterion = get_loss_fn(args.loss, class_counts=class_counts, device=device, beta=args.beta, gamma=args.gamma)
    if args.opt == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.wd)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = None
    if args.sched == 'cosine_warmup':
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: lr_factor(s, total_updates, args.warmup))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_f1 = 0.0
    best_state = None
    best_val_tum_rec = float('nan')
    best_step = 0
    last_val_f1 = float('nan')
    last_val_tum_rec = float('nan')
    stream = batch_stream(len(y_tr), args.batch_size, gen)

    model.train()
    running_loss = 0.0
    for step in range(1, total_updates + 1):
        idx = next(stream)
        images = to_input(x_tr[idx], device)
        if args.aug == 'flip_rot':
            images = augment_flip_rot(images, aug_gen)
        labels = y_tr[idx].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        loss = criterion(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        running_loss += loss.item()

        if step % check_every == 0 or step == total_updates:
            val_acc, val_f1, yv, pv = evaluate(model, x_va, y_va, device, use_amp)
            _, vrec, _, _ = class_metrics(yv, pv)
            val_tum_rec = float(vrec[TUM])
            last_val_f1, last_val_tum_rec = float(val_f1), val_tum_rec
            avg_loss = running_loss / check_every
            cur_lr = optimizer.param_groups[0]['lr']
            print(f"Update {step}/{total_updates} | lr={cur_lr:.2e} | train_loss={avg_loss:.4f} | "
                  f"val_acc={val_acc:.4f} | val_macroF1={val_f1:.4f} | val_TUM_recall={val_tum_rec:.4f}", flush=True)
            running_loss = 0.0
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_val_tum_rec = val_tum_rec
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
            model.train()

    # 1) 마지막 시점 모델 (철민 님처럼 30 epoch 다 학습한 모델)
    last_acc, last_f1, yl, pl = evaluate(model, x_te, y_te, device, use_amp)
    lprec, lrec, lf1, lothers = class_metrics(yl, pl)
    # 2) 검증 macro-F1 최고 시점 모델 (기존 방식)
    model.load_state_dict(best_state)
    test_acc, test_f1, y_true, y_pred = evaluate(model, x_te, y_te, device, use_amp)
    prec, rec, f1, others_recall = class_metrics(y_true, y_pred)

    # 혼동행렬 저장 (행=실제, 열=예측)
    os.makedirs(args.cm_dir, exist_ok=True)
    cm_name = f"{args.loss}_{args.cond}_s{args.seed}_b{args.beta}_g{args.gamma}.npz"
    labs = list(range(NUM_CLASSES))
    np.savez(os.path.join(args.cm_dir, cm_name),
             cm_best=confusion_matrix(y_true, y_pred, labels=labs),
             cm_last=confusion_matrix(yl, pl, labels=labs),
             y_true=np.asarray(y_true, dtype=np.int8),
             pred_best=np.asarray(y_pred, dtype=np.int8),
             pred_last=np.asarray(pl, dtype=np.int8))

    # 점수와 특징 저장 (검증 최고 시점 모델 = 위에서 best_state 를 불러온 상태)
    os.makedirs(args.feat_dir, exist_ok=True)
    va_logit, va_feat = extract(model, x_va, device, use_amp)
    te_logit, te_feat = extract(model, x_te, device, use_amp)
    _, tr_feat = extract(model, x_tr, device, use_amp)
    lin = get_final_linear(model)
    np.savez_compressed(os.path.join(args.feat_dir, cm_name),
                        val_logit=va_logit.astype(np.float32), test_logit=te_logit.astype(np.float32),
                        train_feat=tr_feat.astype(np.float16), val_feat=va_feat.astype(np.float16),
                        test_feat=te_feat.astype(np.float16),
                        y_train=y_tr.numpy().astype(np.int8), y_val=y_va.numpy().astype(np.int8),
                        y_test=y_te.numpy().astype(np.int8),
                        fc_weight=lin.weight.detach().float().cpu().numpy(),
                        fc_bias=lin.bias.detach().float().cpu().numpy())
    print(f"saved feat: {os.path.join(args.feat_dir, cm_name)} | train_feat={tr_feat.shape} test_logit={te_logit.shape}", flush=True)

    print(f"VAL(best-val)   | step={best_step} | val_macroF1={best_val_f1:.4f} | val_TUM_recall={best_val_tum_rec:.4f}")
    print(f"FINAL(best-val) | test_acc={test_acc:.4f} | test_macroF1={test_f1:.4f} | best_val_macroF1={best_val_f1:.4f}")
    print(f"TUM recall={rec[TUM]:.4f} precision={prec[TUM]:.4f} f1={f1[TUM]:.4f} | others_recall={others_recall:.4f}")
    print(f"FINAL(last)     | test_acc={last_acc:.4f} | test_macroF1={last_f1:.4f} | TUM recall={lrec[TUM]:.4f}")

    header = ['loss', 'cond', 'seed', 'beta', 'gamma', 'best_val_f1', 'test_acc', 'test_f1',
              'tum_recall', 'tum_precision', 'tum_f1', 'others_recall'] + \
             [f'recall_c{c}' for c in range(NUM_CLASSES)] + \
             ['last_test_acc', 'last_test_f1', 'last_tum_recall', 'last_tum_precision', 'last_others_recall',
              'opt', 'lr', 'wd', 'sched', 'aug', 'amp', 'batch_size', 'total_updates',
              'val_tum_recall', 'last_val_f1', 'last_val_tum_recall', 'best_step']
    row = [args.loss, args.cond, args.seed, args.beta, args.gamma,
           f"{best_val_f1:.4f}", f"{test_acc:.4f}", f"{test_f1:.4f}",
           f"{rec[TUM]:.4f}", f"{prec[TUM]:.4f}", f"{f1[TUM]:.4f}", f"{others_recall:.4f}"] + \
          [f"{r:.4f}" for r in rec] + \
          [f"{last_acc:.4f}", f"{last_f1:.4f}", f"{lrec[TUM]:.4f}", f"{lprec[TUM]:.4f}", f"{lothers:.4f}",
           args.opt, args.lr, args.wd, args.sched, args.aug, int(use_amp), args.batch_size, total_updates,
           f"{best_val_tum_rec:.4f}", f"{last_val_f1:.4f}", f"{last_val_tum_rec:.4f}", best_step]

    file_exists = os.path.isfile(args.out)
    with open(args.out, 'a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


if __name__ == '__main__':
    main()
