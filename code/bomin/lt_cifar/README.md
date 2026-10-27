# lt_cifar — LDAM-DRW 공식 코드 재현 + 한계 검증 (CIFAR-10-LT)

공식 저장소 [kaidic/LDAM-DRW](https://github.com/kaidic/LDAM-DRW) (MIT, commit 2536330)를 가져와 최소한만 고친 것.
기본값으로 돌리면 공식 코드와 같은 학습이다 (ResNet-32, SGD lr 0.1, 200 epoch, 160/180 epoch에 lr 감소, DRW 160 epoch).

## 고친 곳
- `losses.py`: 최신 PyTorch에서 원본이 안 돌아가는 두 줄(uint8 마스크 -> bool, torch.cuda.FloatTensor -> .float()). 계산식은 같음 -> `check_loss.py`로 원본과 값 비교.
- `cifar_train.py`: tensorboardX 선택, 체크포인트 저장은 `--save_ckpt`일 때만, 결과를 JSON으로 저장.
  추가 옵션: `--drw_epoch --max_m --ldam_s` (L2), `--loss_type ARCE|CDB --arce_mode --val_per_class --feedback_per_class` (A1).
- `imbalance_cifar.py`: `--val_per_class`가 0보다 크면 LT를 만들기 전에 클래스마다 그만큼 균형 val로 떼어 둔다(0이면 원본과 동일).
- 원본 파일은 `.orig_*.py`로 남겨 둠.

## 주의
- 공식 코드의 `val_loader`는 실제로 **test set**이다. 공식 "Best Prec@1"은 test로 고른 최고값이라, JSON에는 마지막 epoch 값(`last_acc`)과 함께 둘 다 저장한다.
- 논문 숫자(오류율): CE 29.64, LDAM 26.65, LDAM-DRW 22.97 (CIFAR-10-LT 100배, Table 2).

## 실행 (capstone 폴더에서, master)
```bash
# 0) 데이터: /data/$USER/cifar/cifar-10-python.tar.gz 가 있어야 함
# 1) 점검: 구현 일치 검사 + 3 epoch 짧은 실행
CHECK=1 sbatch -J lt-smoke lt_cifar/scripts/run_cifar.sh lt_cifar/jobs/smoke.txt 2
# 2) 본 실험
sbatch -J lt-L1 lt_cifar/scripts/run_cifar.sh lt_cifar/jobs/L1.txt 2
sbatch -J lt-L2 lt_cifar/scripts/run_cifar.sh lt_cifar/jobs/L2.txt 2
sbatch -J lt-A1 lt_cifar/scripts/run_cifar.sh lt_cifar/jobs/A1.txt 2
# 3) 집계
cd lt_cifar && python aggregate_cifar.py results_cifar
```
