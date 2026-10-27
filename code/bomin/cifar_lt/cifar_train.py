# 공식 LDAM-DRW 코드(kaidic/LDAM-DRW, MIT)의 cifar_train.py를 바탕으로 한 한계 검증용 버전.
# 기본값으로 실행하면 공식 코드와 같은 학습을 한다. 바뀐 곳은 모두 [수정]/[추가] 표시.
#   [수정] tensorboardX가 없어도 돌게, 최신 PyTorch 호환(losses.py), 체크포인트 저장은 --save_ckpt일 때만
#   [추가] --drw_epoch, --max_m, --ldam_s : DRW 시작 시점·margin 민감도 실험 (기본 160 / 0.5 / 30 = 공식값)
#          lr 감소 시점은 전체 epoch의 80%/90% (기본 200 epoch -> 160/180 = 공식값)
#   [추가] --loss_type ARCE | CDB, --arce_mode full|only_n, --val_per_class, --feedback_per_class
#   [추가] --save_state_at/--resume_state/--inject_f1/--after_mode : ARCE 붕괴 개입 실험
#   [추가] 결과를 JSON 하나로 저장: epoch별 test/val 정확도, 마지막 epoch의 클래스별 정확도·macro F1·ECE,
#          사후 Logit Adjustment(tau=1) 정확도, ARCE gamma/beta 기록
import argparse
import json
import os
import random
import time
import warnings
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import models
from sklearn.metrics import confusion_matrix, f1_score
from utils import *
from imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100
from losses import LDAMLoss, FocalLoss, ARCELoss, CDBLoss

try:                                    # [수정] tensorboardX는 선택
    from tensorboardX import SummaryWriter
except ImportError:
    class SummaryWriter:
        def __init__(self, *a, **k): pass
        def add_scalar(self, *a, **k): pass
        def add_scalars(self, *a, **k): pass

model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='PyTorch Cifar Training')
parser.add_argument('--dataset', default='cifar10', help='dataset setting')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet32',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: resnet32)')
parser.add_argument('--loss_type', default="CE", type=str, help='loss type')
parser.add_argument('--imb_type', default="exp", type=str, help='imbalance type')
parser.add_argument('--imb_factor', default=0.01, type=float, help='imbalance factor')
parser.add_argument('--train_rule', default='None', type=str, help='data sampling strategy for train loader')
parser.add_argument('--rand_number', default=0, type=int, help='fix random number for data sampling')
parser.add_argument('--exp_str', default='0', type=str, help='number to indicate which experiment it is')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--epochs', default=200, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=128, type=int,
                    metavar='N',
                    help='mini-batch size')
parser.add_argument('--lr', '--learning-rate', default=0.1, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=2e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')
parser.add_argument('--root_log',type=str, default='log')
parser.add_argument('--root_model', type=str, default='checkpoint')
# [추가]
parser.add_argument('--data_root', type=str, default='./data')
parser.add_argument('--out_json', type=str, default='', help='결과 JSON 경로 (기본: log/<store_name>/result.json)')
parser.add_argument('--save_ckpt', action='store_true', help='공식 코드처럼 매 epoch 체크포인트 저장')
parser.add_argument('--drw_epoch', type=int, default=-1, help='DRW 시작 epoch (기본: 전체의 80%%, 200 epoch이면 160)')
parser.add_argument('--max_m', type=float, default=0.5)
parser.add_argument('--ldam_s', type=float, default=30.0)
parser.add_argument('--arce_mode', type=str, default='full', choices=['full', 'only_n'])
parser.add_argument('--cdb_tau', type=float, default=1.0)
parser.add_argument('--val_per_class', type=int, default=0,
                    help='>0이면 train에서 클래스당 이만큼 떼어 균형 val을 만든다 (ARCE/CDB에 필요)')
parser.add_argument('--feedback_per_class', type=int, default=0,
                    help='>0이면 ARCE/CDB 피드백에는 val 중 클래스당 이만큼만 쓴다 (val 크기 민감도 실험)')
# [추가] 개입 실험 (ARCE 붕괴 원인 확인): 중간 상태 저장 -> 그 상태에서 F1을 바꿔 넣고 이어 돌리기
parser.add_argument('--save_state_at', type=int, default=0, help='이 epoch이 끝난 직후 전체 상태(모델·optimizer·loss·RNG)를 저장')
parser.add_argument('--state_path', type=str, default='', help='상태 파일 경로 (저장/불러오기)')
parser.add_argument('--stop_after_state', action='store_true', help='상태를 저장한 뒤 학습을 멈춘다 (부모 run)')
parser.add_argument('--resume_state', action='store_true', help='--state_path 상태에서 이어 돌린다 (갈래 run)')
parser.add_argument('--inject_class', type=int, default=9, help='F1을 바꿔 넣을 클래스 (CIFAR-10-LT에서 가장 희귀한 9번)')
parser.add_argument('--inject_f1', type=float, default=-1.0, help='>=0이면 이어 돌리기 직전 그 클래스의 피드백 F1을 이 값으로 바꿔 gamma를 한 번 다시 계산')
parser.add_argument('--after_mode', type=str, default='', choices=['', 'full', 'only_n'],
                    help='충격 뒤의 ARCE 갱신 방식 (only_n = 이후 F1 피드백을 끔)')
best_acc1 = 0


def main():
    args = parser.parse_args()
    args.store_name = '_'.join([args.dataset, args.arch, args.loss_type, args.train_rule, args.imb_type, str(args.imb_factor), args.exp_str])
    prepare_folders(args)
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    ngpus_per_node = torch.cuda.device_count()
    main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    global best_acc1
    args.gpu = gpu
    if args.drw_epoch < 0:
        args.drw_epoch = int(round(args.epochs * 0.8))
    if args.loss_type in ('ARCE', 'CDB') and args.val_per_class <= 0:
        raise SystemExit('ARCE/CDB는 --val_per_class > 0 이 필요합니다')

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    # create model
    print("=> creating model '{}'".format(args.arch))
    num_classes = 100 if args.dataset == 'cifar100' else 10
    use_norm = True if args.loss_type == 'LDAM' else False
    model = models.__dict__[args.arch](num_classes=num_classes, use_norm=use_norm)

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        # DataParallel will divide and allocate batch_size to all available GPUs
        model = torch.nn.DataParallel(model).cuda()

    optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)

    cudnn.benchmark = True
    if args.resume_state:                                   # [추가] 갈래끼리 같은 계산이 되도록 결정론 모드
        cudnn.benchmark = False
        cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    # Data loading code

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    if args.dataset == 'cifar10':
        train_dataset = IMBALANCECIFAR10(root=args.data_root, imb_type=args.imb_type, imb_factor=args.imb_factor, rand_number=args.rand_number, train=True, download=True, transform=transform_train, val_per_class=args.val_per_class)
        val_dataset = datasets.CIFAR10(root=args.data_root, train=False, download=True, transform=transform_val)
        base_cls = datasets.CIFAR10
    elif args.dataset == 'cifar100':
        train_dataset = IMBALANCECIFAR100(root=args.data_root, imb_type=args.imb_type, imb_factor=args.imb_factor, rand_number=args.rand_number, train=True, download=True, transform=transform_train, val_per_class=args.val_per_class)
        val_dataset = datasets.CIFAR100(root=args.data_root, train=False, download=True, transform=transform_val)
        base_cls = datasets.CIFAR100
    else:
        warnings.warn('Dataset is not listed')
        return
    cls_num_list = train_dataset.get_cls_num_list()
    print('cls num list:')
    print(cls_num_list)
    args.cls_num_list = cls_num_list

    # [추가] 균형 validation (train에서 떼어 둔 것). 이름 주의: 공식 코드의 val_loader는 사실 test set이다.
    holdout_loader, feedback_loader = None, None
    if args.val_per_class > 0:
        hold = base_cls(root=args.data_root, train=False, download=False, transform=transform_val)
        hold.data, hold.targets = train_dataset.val_data, list(train_dataset.val_targets)
        holdout_loader = torch.utils.data.DataLoader(hold, batch_size=100, shuffle=False,
                                                     num_workers=args.workers, pin_memory=True)
        if 0 < args.feedback_per_class < args.val_per_class:
            t = np.array(hold.targets)
            rng = np.random.RandomState(1000 + args.rand_number + (args.seed or 0))
            pick = np.concatenate([rng.choice(np.where(t == c)[0], args.feedback_per_class, replace=False)
                                   for c in range(num_classes)])
            fb = base_cls(root=args.data_root, train=False, download=False, transform=transform_val)
            fb.data, fb.targets = hold.data[pick], t[pick].tolist()
            feedback_loader = torch.utils.data.DataLoader(fb, batch_size=100, shuffle=False,
                                                          num_workers=args.workers, pin_memory=True)
        else:
            feedback_loader = holdout_loader

    train_sampler = None

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.workers, pin_memory=True, sampler=train_sampler)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=100, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # init log for training
    log_training = open(os.path.join(args.root_log, args.store_name, 'log_train.csv'), 'w')
    log_testing = open(os.path.join(args.root_log, args.store_name, 'log_test.csv'), 'w')
    with open(os.path.join(args.root_log, args.store_name, 'args.txt'), 'w') as f:
        f.write(str(args))
    tf_writer = SummaryWriter(log_dir=os.path.join(args.root_log, args.store_name))

    # [추가] 피드백형 loss는 학습 내내 같은 객체를 유지해야 한다 (공식 코드는 매 epoch criterion을 새로 만든다)
    feedback_loss = None
    if args.loss_type == 'ARCE':
        feedback_loss = ARCELoss(cls_num_list, total_epochs=args.epochs, mode=args.arce_mode)
    elif args.loss_type == 'CDB':
        feedback_loss = CDBLoss(num_classes, tau=args.cdb_tau)
    history = []
    t_start = time.time()

    # [추가] 개입 실험: 저장된 상태에서 이어 돌리기 + F1 바꿔 넣기
    intervention = None
    if args.resume_state:
        st = torch.load(args.state_path, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'])
        optimizer.load_state_dict(st['optimizer'])
        args.start_epoch = st['epoch']
        best_acc1 = st['best_acc1']
        history = st['history']
        if feedback_loss is not None and st.get('loss') is not None:
            for k, v in st['loss'].items():
                setattr(feedback_loss, k, v)
        torch.set_rng_state(st['rng_torch'])
        if st.get('rng_cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(st['rng_cuda'], device=args.gpu or 0)
        np.random.set_state(st['rng_np'])
        random.setstate(st['rng_py'])
        intervention = {'from_epoch': st['epoch'], 'inject_class': args.inject_class, 'inject_f1': args.inject_f1,
                        'after_mode': args.after_mode,
                        'gamma_before': [float(g) for g in feedback_loss.gamma] if feedback_loss is not None else None}
        if args.inject_f1 >= 0 and isinstance(feedback_loss, ARCELoss):
            real = list(history[-1]['feedback_f1'])
            f = list(real)
            intervention['f1_before'] = f[args.inject_class]
            f[args.inject_class] = args.inject_f1
            feedback_loss.recompute(f, beta_f1=real)       # 충격은 원래(full) 식으로 한 번. beta는 실제 F1로
            intervention['beta_before'] = int(st['loss']['beta']) if st.get('loss') else None
        if args.after_mode and isinstance(feedback_loss, ARCELoss):
            feedback_loss.mode = args.after_mode           # 그 뒤 갱신 방식
        if feedback_loss is not None and hasattr(feedback_loss, 'gamma'):
            intervention['gamma_after'] = [float(g) for g in feedback_loss.gamma]
            intervention['beta_after'] = getattr(feedback_loss, 'beta', None)
        print('[resume]', json.dumps(intervention), flush=True)

    for epoch in range(args.start_epoch, args.epochs):
        adjust_learning_rate(optimizer, epoch, args)

        if args.train_rule == 'None':
            train_sampler = None
            per_cls_weights = None
        elif args.train_rule == 'Resample':
            train_sampler = ImbalancedDatasetSampler(train_dataset)
            per_cls_weights = None
        elif args.train_rule == 'Reweight':
            train_sampler = None
            beta = 0.9999
            effective_num = 1.0 - np.power(beta, cls_num_list)
            per_cls_weights = (1.0 - beta) / np.array(effective_num)
            per_cls_weights = per_cls_weights / np.sum(per_cls_weights) * len(cls_num_list)
            per_cls_weights = torch.FloatTensor(per_cls_weights).cuda(args.gpu)
        elif args.train_rule == 'DRW':
            train_sampler = None
            idx = 1 if epoch >= args.drw_epoch else 0      # [수정] 공식: epoch // 160
            betas = [0, 0.9999]
            effective_num = 1.0 - np.power(betas[idx], cls_num_list)
            per_cls_weights = (1.0 - betas[idx]) / np.array(effective_num)
            per_cls_weights = per_cls_weights / np.sum(per_cls_weights) * len(cls_num_list)
            per_cls_weights = torch.FloatTensor(per_cls_weights).cuda(args.gpu)
        else:
            warnings.warn('Sample rule is not listed')

        if args.loss_type == 'CE':
            criterion = nn.CrossEntropyLoss(weight=per_cls_weights).cuda(args.gpu)
        elif args.loss_type == 'LDAM':
            criterion = LDAMLoss(cls_num_list=cls_num_list, max_m=args.max_m, s=args.ldam_s, weight=per_cls_weights).cuda(args.gpu)
        elif args.loss_type == 'Focal':
            criterion = FocalLoss(weight=per_cls_weights, gamma=1).cuda(args.gpu)
        elif feedback_loss is not None:
            criterion = feedback_loss
        else:
            warnings.warn('Loss type is not listed')
            return

        # train for one epoch
        train(train_loader, model, criterion, optimizer, epoch, args, log_training, tf_writer)

        # evaluate on validation set  (공식 코드: 실제로는 test set)
        acc1 = validate(val_loader, model, criterion, epoch, args, log_testing, tf_writer)

        # remember best acc@1 and save checkpoint
        is_best = acc1 > best_acc1
        best_acc1 = max(acc1, best_acc1)

        tf_writer.add_scalar('acc/test_top1_best', best_acc1, epoch)
        output_best = 'Best Prec@1: %.3f\n' % (best_acc1)
        print(output_best)
        log_testing.write(output_best + '\n')
        log_testing.flush()

        # [추가] 균형 val 평가 + 피드백 갱신 + 기록
        rec = {'epoch': epoch + 1, 'test_acc': float(acc1)}
        if holdout_loader is not None:
            vy, vl = collect(holdout_loader, model, args)
            vp = vl.argmax(1)
            rec['val_acc'] = float((vp == vy).mean() * 100)
            rec['val_macro_f1'] = float(f1_score(vy, vp, average='macro'))
            if feedback_loss is not None:
                if feedback_loader is holdout_loader:
                    fy, fp = vy, vp
                else:
                    fy, fl = collect(feedback_loader, model, args)
                    fp = fl.argmax(1)
                if args.loss_type == 'ARCE':
                    f1c = f1_score(fy, fp, labels=list(range(num_classes)), average=None, zero_division=0)
                    feedback_loss.update(f1c.tolist())
                    rec.update({'beta': feedback_loss.beta, 'gamma': [float(g) for g in feedback_loss.gamma],
                                'feedback_f1': f1c.tolist()})
                else:
                    cm = confusion_matrix(fy, fp, labels=list(range(num_classes))).astype(float)
                    accs = np.diag(cm) / np.maximum(cm.sum(1), 1)
                    feedback_loss.update(accs.tolist())
                    rec.update({'cdb_weight': [float(w) for w in feedback_loss.weight]})
        history.append(rec)

        if args.save_state_at and epoch + 1 == args.save_state_at:      # [추가] 개입 실험용 전체 상태
            os.makedirs(os.path.dirname(args.state_path) or '.', exist_ok=True)
            torch.save({
                'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'best_acc1': best_acc1, 'history': history,
                'loss': ({'e': feedback_loss.e, 'beta': feedback_loss.beta, 'gamma': feedback_loss.gamma.clone(),
                          'mode': feedback_loss.mode} if isinstance(feedback_loss, ARCELoss) else None),
                'rng_torch': torch.get_rng_state(),
                'rng_cuda': torch.cuda.get_rng_state(device=args.gpu or 0) if torch.cuda.is_available() else None,
                'rng_np': np.random.get_state(), 'rng_py': random.getstate(),
            }, args.state_path)
            print('[state saved] epoch %d -> %s' % (epoch + 1, args.state_path), flush=True)
            if args.stop_after_state:
                break

        if args.save_ckpt:
            save_checkpoint(args, {
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'best_acc1': best_acc1,
                'optimizer' : optimizer.state_dict(),
            }, is_best)

    # [추가] 마지막 epoch 모델로 test 상세 평가 -> JSON
    ty, tl = collect(val_loader, model, args)
    scale = args.ldam_s if args.loss_type == 'LDAM' else 1.0      # LDAM 출력은 cosine -> s배가 실제 logit
    z = tl * scale
    pred = z.argmax(1)
    cm = confusion_matrix(ty, pred, labels=list(range(num_classes))).astype(float)
    prior = np.array(cls_num_list, dtype=np.float64) / np.sum(cls_num_list)
    pred_la = (z - np.log(prior)[None, :]).argmax(1)              # 사후 Logit Adjustment, tau=1
    res = {
        'args': {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, bool, list))},
        'cls_num_list': cls_num_list,
        'last_acc': float((pred == ty).mean() * 100),
        'best_acc_on_test': float(best_acc1),                      # 공식 코드 방식 (test로 고른 최고값)
        'last_per_class_acc': (np.diag(cm) / cm.sum(1)).tolist(),
        'last_macro_f1': float(f1_score(ty, pred, average='macro')),
        'last_ece': ece(z, ty),
        'posthoc_la_acc': float((pred_la == ty).mean() * 100),
        'posthoc_la_per_class_acc': (np.diag(confusion_matrix(ty, pred_la, labels=list(range(num_classes))))
                                     / np.bincount(ty, minlength=num_classes)).tolist(),
        'minutes': (time.time() - t_start) / 60,
        'history': history,
        'intervention': intervention,
    }
    if holdout_loader is not None:                                 # val로 고른 epoch의 test 정확도 (정직한 선택)
        bi = int(np.argmax([h['val_acc'] for h in history]))
        res['val_selected_epoch'] = history[bi]['epoch']
        res['val_selected_test_acc'] = history[bi]['test_acc']
    out = args.out_json or os.path.join(args.root_log, args.store_name, 'result.json')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print('[done] last acc %.2f | best(test) %.2f | LA %.2f | ECE %.4f -> %s'
          % (res['last_acc'], res['best_acc_on_test'], res['posthoc_la_acc'], res['last_ece'], out))


@torch.no_grad()
def collect(loader, model, args):
    """[추가] 라벨과 logits(numpy)을 모은다."""
    model.eval()
    ys, ls = [], []
    for input, target in loader:
        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        ls.append(model(input).float().cpu())
        ys.append(target)
    model.train()
    return torch.cat(ys).numpy(), torch.cat(ls).numpy()


def ece(logits, y, n_bins=15):
    """[추가] Expected Calibration Error (15 bins)."""
    z = logits - logits.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    conf, pred = p.max(1), p.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def train(train_loader, model, criterion, optimizer, epoch, args, log, tf_writer):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    # switch to train mode
    model.train()

    end = time.time()
    for i, (input, target) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)

        # compute output
        output = model(input)
        loss = criterion(output, target)

        # measure accuracy and record loss
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            output = ('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                      'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses, top1=top1, top5=top5, lr=optimizer.param_groups[-1]['lr'] * 0.1))  # TODO
            log.write(output + '\n')     # [수정] 화면 출력은 생략(로그 파일에는 그대로 기록)
            log.flush()

    tf_writer.add_scalar('loss/train', losses.avg, epoch)
    tf_writer.add_scalar('acc/train_top1', top1.avg, epoch)
    tf_writer.add_scalar('acc/train_top5', top5.avg, epoch)
    tf_writer.add_scalar('lr', optimizer.param_groups[-1]['lr'], epoch)

def validate(val_loader, model, criterion, epoch, args, log=None, tf_writer=None, flag='val'):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    # switch to evaluate mode
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        end = time.time()
        for i, (input, target) in enumerate(val_loader):
            if args.gpu is not None:
                input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)

            # compute output
            output = model(input)
            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

        cf = confusion_matrix(all_targets, all_preds).astype(float)
        cls_cnt = cf.sum(axis=1)
        cls_hit = np.diag(cf)
        cls_acc = cls_hit / cls_cnt
        output = ('{flag} Results: Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f} Loss {loss.avg:.5f}'
                .format(flag=flag, top1=top1, top5=top5, loss=losses))
        out_cls_acc = '%s Class Accuracy: %s'%(flag,(np.array2string(cls_acc, separator=',', formatter={'float_kind':lambda x: "%.3f" % x})))
        print('[epoch %d] %s' % (epoch + 1, output), flush=True)
        if log is not None:
            log.write(output + '\n')
            log.write(out_cls_acc + '\n')
            log.flush()

        tf_writer.add_scalar('loss/test_'+ flag, losses.avg, epoch)
        tf_writer.add_scalar('acc/test_' + flag + '_top1', top1.avg, epoch)
        tf_writer.add_scalar('acc/test_' + flag + '_top5', top5.avg, epoch)
        tf_writer.add_scalars('acc/test_' + flag + '_cls_acc', {str(i):x for i, x in enumerate(cls_acc)}, epoch)

    model.train()
    return float(top1.avg)

def adjust_learning_rate(optimizer, epoch, args):
    """공식: 5 epoch warmup, 160 epoch 뒤 x0.01, 180 epoch 뒤 x0.0001.
    [수정] 감소 시점을 전체 epoch의 80%/90%로 표현 (200 epoch이면 160/180으로 공식과 동일)"""
    epoch = epoch + 1
    d1, d2 = int(round(args.epochs * 0.8)), int(round(args.epochs * 0.9))
    if epoch <= 5:
        lr = args.lr * epoch / 5
    elif epoch > d2:
        lr = args.lr * 0.0001
    elif epoch > d1:
        lr = args.lr * 0.01
    else:
        lr = args.lr
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

if __name__ == '__main__':
    main()
