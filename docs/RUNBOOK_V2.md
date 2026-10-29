# 실행 순서 v2 (계산 노드 기준)

규칙: Seraph에서는 AI 에이전트를 실행하지 않는다. master 노드에서는 `sbatch` 제출과 파일 편집만 하고, Python·압축 해제·
대량 복사·재귀 검색은 `srun`/`sbatch`로 받은 계산 노드에서만 한다 (`AGENTS.md` §0). 아래 경로는 예시이며 각자 계정에 맞춘다.

## 0. 한 번만 준비

1. 저장소: `/data/$USER/capstone-kpu-main` (브랜치 `baseline-v2` 또는 병합 후 `main`).
2. Python 환경: `requirements.txt` + 하드웨어에 맞는 torch (파일 안내 참고). 설치 후 `pip freeze`를 따로 보관.
3. ImageNet ResNet-18 가중치: 인터넷 되는 내 컴퓨터에서 torchvision 공식 파일(`resnet18-f37072fd.pth`, `ResNet18_Weights.IMAGENET1K_V1`)을
   받아 `/data/$USER/torch_home/`에 둔다. 학습기는 다운로드하지 않고 `--weights`로 받은 파일의 SHA256을 run.json에 기록한다.
   팀이 확인한 해시는 `configs/verified_weights.json`에 있다(현아·보민·철민 확인, 10/29). 학습기는 `--weights` 파일의 SHA256이
   이 값과 다르면 시작하지 않는다. 프로토콜 파일의 `model.weights_sha256`은 해시 안정성을 위해 `null`로 둔다(변경 이력 18번).
4. 전달본: `/data/$USER/pathmnist_tar/`에 tar 7개 + `SHA256SUMS.txt` (기존 보민 `prep_data.sh`와 같은 위치).

## 1. 데이터 준비·검사 (job 안에서)

```bash
srun --gres=gpu:1 --pty bash      # 또는 sbatch 안에서
cd /data/$USER/capstone-kpu-main
bash scripts/seraph/prep_data_v2.sh --tar-dir /data/$USER/pathmnist_tar --dest /local_datasets/$USER \
     --repo /data/$USER/capstone-kpu-main --python "$(which python)"
python tools/check_data_v2.py --manifests data_manifests/pm224_v2_p11
```

- 처음 배정된 노드에서는 tar 해시·내부 경로 → staging에 풀기 → PNG 26,184장 픽셀 검사 → rename → 완료 서명(`.v2_ready.json`)까지 한다.
- 기존 `prep_data.sh`로 이미 풀어 둔 폴더가 있으면 지우지 않고 픽셀 검사로 확인한 뒤에만 서명을 붙인다. `.ready`만으로는 건너뛰지 않는다.
- 다른 job이 준비 중이면 lock을 기다린다. 남은 lock은 사람이 확인한 뒤 `--break-stale-lock`.
- 검사 보고서(`.v2_check_report.json`)는 결과를 팀과 공유할 때 `data_manifests/pm224_v2_p11/verification/`에 복사해 커밋한다.

## 2. GPU smoke (본 실험 전, 결과 레코드를 쓰지 않음)

```bash
OWNER=<나> METHOD=ce COND=tum_0050 SUBSET=r101 SEED=11 SMOKE_UPDATES=140 sbatch scripts/seraph/run_v2.sbatch
OWNER=<나> METHOD=ce COND=tum_0050 SUBSET=r101 SEED=11 EXPOSURE=4 SMOKE_UPDATES=140 sbatch scripts/seraph/run_v2.sbatch
```

확인하고 `docs/VALIDATION_V2.md` §3에 적을 것: (1) `skipped=0`인가 (AMP 첫 update skip 여부 — 생기면 strict 규칙상 본 run이
`invalid_amp_skip`이 되므로 팀이 새 protocol_id로 정책을 정함) (2) 140 update 시간·GPU 메모리 (3) 같은 명령을 두 번 돌렸을 때
`items_digest`가 같은가 (4) 캐시 생성 시간. 측정하지 않은 값은 적지 않는다. smoke 산출물은 `<artifacts>/smoke__<run_id>/`.

## 3. 정렬 실험 (제안서 §7.1, 시드 11)

S0 기존 현아 코드·전달본(r011)·epoch 30 → S1 데이터 v2(r101) → S2 4,200 update → S3 `code/v2/train.py`. 기존 코드는 기존 경로 그대로
쓰고, v2 데이터로 기존 로더를 쓰려면 `python tools/build_data_v2.py link ... --link-root /local_datasets/$USER/pm224_v2_links`.

## 4. 본 학습 (train + val만)

`configs/experiments_v2.json`의 블록 순서대로 제출한다. 예:

```bash
for S in 11 22 33 44 55 66 77 88 99 110; do
  OWNER=hyeona METHOD=ce COND=balanced_1000 SUBSET=r101 SEED=$S sbatch scripts/seraph/run_v2.sbatch   # pool1000 참조선
  OWNER=hyeona METHOD=ce COND=tum_0050 SUBSET=r101 SEED=$S sbatch scripts/seraph/run_v2.sbatch        # A
done
for K in 2 4 10 20; do for S in 11 22 33 44 55; do
  OWNER=cheolmin METHOD=ce COND=tum_0050 SUBSET=r101 EXPOSURE=$K SEED=$S sbatch scripts/seraph/run_v2.sbatch   # B
done; done
# C: SOURCE=gen GEN_VERSION=<버전> (생성본 manifest·binding이 생긴 뒤)   D: MIXUP=1 EXPOSURE=<k*>
# 가중 손실 + EXPOSURE>1: WEIGHT_BASIS=unique   P2-cos(LDAM 계열): PROTOCOL=configs/protocol_p2_cos.json
```

결과: `results/<owner>/<method>/<run_id>/run.json`(status=trained). 비공개 산출물은 `/data/$USER/pm224_v2_artifacts/<run_id>/`.
중단되면 같은 명령에 `RESUME=1`. `invalid_amp_skip`/`failed` run은 지우지 않고 커밋한다(평균에서 자동 제외).

## 5. 선택 잠금 (test를 보지 않음, 내 컴퓨터에서 가능)

```bash
git pull   # 팀원들의 run.json
python tools/select_v2.py --selection k_star --comparisons configs/comparisons_v2.json --results results \
       --out results/analysis/selection_lock_k_star.json
```

k*가 잠기면 B·C의 k*만 시드 66–110을 추가하고 D(k*)·최종 후보(`final-combos`)를 돌린 뒤:

```bash
python tools/select_v2.py --selection final --k-star-lock results/analysis/selection_lock_k_star.json \
       --comparisons configs/comparisons_v2.json --results results --out results/analysis/selection_lock_final.json
```

잠금 파일은 커밋하고 다시 만들지 않는다. 유효 후보가 없으면 `no_eligible_candidate`로 끝나며 규칙을 완화하지 않는다.

## 6. test 평가 (계산 노드, checkpoint가 있는 곳)

```bash
python code/v2/evaluate.py --run results/<owner>/<method>/<run_id>/run.json --checkpoint last --postprocess raw \
  --protocol configs/protocol_p2.json --manifests data_manifests/pm224_v2_p11 \
  --pool-root /local_datasets/$USER/pathmnist224_TUM_seed11 --cache-root /local_datasets/$USER/pm224_v2_cache \
  --artifacts-root /data/$USER/pm224_v2_artifacts \
  --lock results/analysis/selection_lock_k_star.json --comparisons configs/comparisons_v2.json
```

- 주 분석은 `--checkpoint last --postprocess raw`. best-val은 `--checkpoint best`로 따로.
- 보정: A에 `--postprocess la`, 확률 보정 `--postprocess ts` (둘 다 val_cal만으로 맞춤).
- t-SNE가 필요하면 `--save-features` 후 `python tools/make_viz.py --v2-run <run.json> --artifacts-root ... --checkpoint last --postprocess raw`.

## 7. 통계·대시보드

```bash
python tools/stats_v2.py --comparisons configs/comparisons_v2.json --results results \
  --k-star-lock results/analysis/selection_lock_k_star.json --final-lock results/analysis/selection_lock_final.json \
  --out results/analysis/baseline_v2_confirmatory_v1 [--artifacts-root /data/$USER/pm224_v2_artifacts]   # McNemar는 서버에서
python tools/validate.py results && python tools/collect.py results runs.json && python tools/build_dashboard.py runs.json site/index.html results
git add results/<내 이름> results/analysis && git commit -m "v2 ... 결과 추가" && git push
```

가족(J1–J4) 중 하나라도 미완료면 판정은 `pending`이다. p≥0.05를 '같다'로 쓰지 않는다.
