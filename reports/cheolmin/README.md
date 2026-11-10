# 철민의 PathMNIST 희소 TUM 실험

| 실험 | 공유 상태 | 학습 및 평가 | 결과 |
|---|---|---|---|
| 원본 반복 B와 TUM 내부 Mixup C | 탐색 또는 실패 기록 | [생성기](../../tools/gen_mixup_intra.py), [학습 진입점](../../tools/train_mixintra.py), [실행 절차](../../docs/RUNBOOK_MIXINTRA_FULL.md) | [39쌍의 검증 비교와 무효 실행](../../docs/experiments/mixintra_validation_20261101/README.md) |
| ABCDEF 손실 및 MARC 비교 | 재실행에 필요한 코드, 설정, 결과가 연결됨 | [훈련과 평가](../../code/cheolmin/abcdef/run.py), [제출](../../scripts/seraph/submit_abcdef.sh), [작업 스크립트](../../scripts/seraph/abcdef_job.sbatch) | [시드별 검증과 test 지표](loss_metrics.csv)의 `source=abcdef` |
| 신규 FP32 손실 비교 | 재실행에 필요한 코드, 설정, 결과가 연결됨 | [훈련과 평가](../../code/cheolmin/loss_fp32/train.py), [제출 및 집계](../../scripts/seraph/loss_fp32.sh) | [시드별 지표](loss_metrics.csv)의 `source=new`, [선정 조건](selected_condition.json) |

## 공통 입력과 비교 범위

PathMNIST 224의 r101, tum_0050에서 ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR은 각각 1,000장, TUM은 50장을 사용했다. 시드는 11, 22, 33, 44, 55다. ImageNet IMAGENET1K_V1으로 초기화한 ResNet-18에 RGB 평균 (0.485, 0.456, 0.406), 표준편차 (0.229, 0.224, 0.225)를 적용했다. 수평 및 수직 뒤집기 확률은 각각 0.5이고 회전은 90도 단위다. 기본 AdamW 설정은 학습률 0.0003, weight decay 0.0001, betas (0.9, 0.999), batch 64다. 처음 200회는 선형 warmup, 이후 cosine 감쇠를 사용했다. [P2 설정](../../configs/protocol_p2.json), [cosine 설정](../../configs/protocol_p2_cos.json), [고정 데이터 목록](../../data_manifests/pm224_v2_p11)

### TUM 내부 Mixup과 원본 반복

생성본은 같은 TUM 클래스 부모 2, 3, 4장의 RGB 픽셀을 Dirichlet 가중합한 후 반올림해 만든다. 학습 중 online Mixup은 껐다. 같은 노출 배수 k에서 원본 반복 B와 생성본 C를 CE, P2 선형 분류층, FP16으로 비교했다. Mixup2는 k=2, 4, 10, 20이고 Mixup3 및 Mixup4는 k=2, 4다. B 20건과 C 39건이 완료됐다. Mixup4 k=2의 시드 11은 AMP skip으로 무효 처리되어 그 조건의 B와 C 평균은 같은 네 시드로 계산했다. 지표는 val_select의 마지막 4,200회 시점이다. 최종 test 평가는 없다. Mixup2의 TUM F1 차이는 k=2에서 +0.261%p, k=4에서 -0.080%p였다. 39쌍 중 16쌍은 GPU 모델도 달랐다. [조건별 비교표](../../docs/experiments/mixintra_validation_20261101/REPORT.md)

60개 run이 모두 clean revision `0de862efa444cfca9d0267de44bebcd0c7290fe7`을 기록한다. 세부 run ID 및 해시는 기존 B/C 기록에 있다. 원래의 생성 bundle, 원본 이미지, 초기 가중치 및 체크포인트는 서버 자료다. 생성과 단건 학습 명령은 당시 버전의 실행 문서에서 확인할 수 있다. 전체 배열을 제출할 때 사용한 셸 명령은 확인 필요. [당시 실행 문서](https://github.com/qoxkal/capstone-kpu/blob/0de862efa444cfca9d0267de44bebcd0c7290fe7/docs/RUNBOOK_MIXINTRA_FULL.md)

### ABCDEF와 신규 FP32

두 묶음은 원본 exposure 1, FP32, 마지막 4,200회 체크포인트를 사용했다. 선형 분류층은 별도 logit scale을 쓰지 않는다. cosine 실험은 scale 30이며 같은 cosine CE와 비교한다. ABCDEF는 A=CE, B=Balanced Softmax, D=ARCE다. C, E, F는 각각 A, D, B의 3,780회 체크포인트에서 분기한 MARC다. 신규 묶음의 A는 별도로 학습한 CE다. 나머지 8개는 선형 WCE, CB, CE+DRW, Focal, CB+Focal, cosine CE, cosine CE+DRW, cosine LDAM-DRW다.

| 방법 | 실제 손실 및 평가 점수 |
|---|---|
| CE와 Balanced Softmax | CE는 원점수 z에 교차 엔트로피를 적용한다. B는 학습 때 각 클래스에 log(n_c)를 더해 CE(z + log n, y)를 최소화하고 평가에는 z를 쓴다. |
| WCE, CB, CE+DRW | WCE 가중치는 N/(9 n_c), CB는 (1−β)/(1−β^n_c)에 비례하며 β=0.999다. 배치의 가중 CE 합을 정답 가중치 합으로 나눈다. CE+DRW는 0부터 센 u가 3360에 도달할 때 CB 가중치를 켠다. |
| Focal, CB+Focal | −max(1−p_y, 10⁻⁶)^γ log(p_y), γ=1. CB+Focal에는 β=0.999의 클래스 가중치를 곱한다. [구현](../../code/hyeona/losses.py) |
| LDAM-DRW | 정답 클래스의 cosine 점수에서 n_c^(-1/4)에 비례하는 마진(최대 0.5)을 빼고 scale 30으로 CE를 계산한다. u≥3360부터 β=0.999의 CB 가중치를 쓴다. 평가에서는 마진을 빼지 않고 30배 cosine 점수를 쓴다. [구현](../../code/bomin/pathmnist/losses/ldam.py) |
| ARCE | 처음에는 CE다. 140회마다 val_feedback의 클래스별 F1을 사용한다. t=e/30, b=clip(floor(t^0.8+mean(F1)),0,1)일 때 다음 구간의 가중치는 (1−b)+b×[(1/(n_c max(F1_c,0.01)))/Σ_j(1/n_j)]^t 이다. 가중 CE를 배치 크기로 나눈다. 평가는 원점수를 쓴다. [구현](../../code/bomin/pathmnist/losses/arce.py) |
| MARC | 마지막 420회는 기반 모델을 동결하고 학습 이미지에서 클래스별 a, b만 맞춘다. 보정 점수는 a_c z_c + ‖W_c‖ b_c이고 초기값은 a=1, b=0이다. 역빈도 가중치를 클래스 평균 1로 맞춘 CE 배치 평균, AdamW lr=0.001, weight decay=0을 사용한다. 검증 및 test에 같은 보정을 적용한다. |

공식 val_all에서 기존 A보다 비TUM Macro-F1이 1%p 넘게 낮은 후보를 제외하고, 평균 TUM recall, TUM F1 순으로 선택했다. 완전 동률 때 후보 순서는 기존 A, WCE, CB, CE+DRW, B, D다. MARC와 cosine 모델은 별도 비교다. B의 검증 TUM recall은 95.35%, test는 92.91%였다. test TUM F1은 95.19%, 비TUM Macro-F1은 기존 A보다 0.454%p 높았다. ARCE 피드백 자료는 val_all과 겹친다. 이 수치는 단일 부분집합의 5시드 평균이며 시드별 모델을 앙상블하지 않았다. [검증과 test 선정 결과](selected_condition.json)

CSV 한 행은 (source, arm, seed, split) 하나다. 제출본의 15개 조건에서 val과 test 각각 75개를 확인했다. 해당 조건과 시드가 하나라도 빠지면 이 표에서 5시드 평균을 계산할 수 없다. 시드 및 split별 표본 수와 순서 해시, 원래 signature, 기록이 있는 경우 training_stamp와 protocol_hash를 보존했다. 이 묶음은 전용 평가기로 공식 test를 읽은 과거 분석이므로 v2 선택 잠금 이후의 정식 run으로 집계하지 않는다. 중단 후 재시작한 개별 job 이력은 확인 필요.

## 실행 버전과 절차

ABCDEF run.py와 신규 train.py는 제출본과 바이트가 같다. 150개 원자료의 signature를 데이터 계획, 시드, 가중치 해시, run.py로 재계산했고, training_stamp가 있는 신규 결과는 손실 구현과 train.py 해시까지 대조했다. 제출본의 공통 코드와 고정 설정은 아래 과거 버전을 기준으로 사용할 수 있다. 실제 실행 저장소의 전체 HEAD와 미커밋 변경 여부는 확인 필요다. PR 기준 main(998a3e9)에서는 제출본과 비교해 공통 augment.py, config.py, train.py가 달라졌다.

새 로컬 작업 트리에서 과거 공통 파일과 이 PR의 개인 코드를 조합한다. 이 명령은 현재 브랜치의 파일을 수정하지 않는다. PR 브랜치를 fetch한 체크아웃에서 실행한다.

```bash
archive_revision=$(git rev-parse HEAD)  # 이 README가 포함된 커밋
git worktree add --detach ../capstone-loss-replay 21116a1615d8273a4c6d91e5f4a22f65292aeb19
cd ../capstone-loss-replay
git restore --source="$archive_revision" -- code/cheolmin scripts/seraph/abcdef_job.sbatch scripts/seraph/submit_abcdef.sh scripts/seraph/loss_fp32.sh tests/test_abcdef.py
```

제출본에 기록된 두 진입점은 아래와 같다. 개인 코드의 위치와 FP32 제출 시 Slurm 인자 전달 방식을 공개본에 맞췄다. 원래 터미널의 전체 인자 및 환경값은 확인 필요다. 실행에 필요한 자료는 서버의 PathMNIST 224 원본, 해시가 맞는 ResNet-18 초기 가중치, 동일한 CUDA 환경(torch 2.5.1+cu121, torchvision 0.20.1+cu121)이다. 기존 모델만 평가하려면 시드별 final.pt와 원래 실행 서명이 필요하다.

```bash
export REPO="$PWD"
# POOL, WEIGHTS, PY는 실제 데이터, 초기 가중치, Python 실행 파일로 설정한다.
# OUT과 LOSS_OUT은 서로 겹치지 않는 새 절대 경로로 설정한다.
# SLURM_OPTIONS는 사용자가 승인받은 자원 옵션을 담은 Bash 배열이다.
bash scripts/seraph/submit_abcdef.sh all "${SLURM_OPTIONS[@]}"
# 첫 배열과 후속 단계가 모두 완료된 다음 제출한다.
export OLD_OUT="$OUT"
bash scripts/seraph/loss_fp32.sh all "${SLURM_OPTIONS[@]}"
```

원자료를 이미 보유한 경우 계산 노드에서 `bash scripts/seraph/loss_fp32.sh collect all`로 test 집계만 다시 만들 수 있다. 신규 체크포인트가 필요할 때만 학습 작업을 제출한다. 이번 정리에서는 학습 및 GPU 평가를 실행하지 않았다.
