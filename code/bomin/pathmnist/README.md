# Capstone — PathMNIST-224 TUM 희소 실험, loss balancing (세라프 실행용)

데이터: `pathmnist224_TUM_seed11` (9클래스, TUM=8번이 희소: 1000/500/200/100/50장, 나머지 클래스는 1000장 고정,
val 10,004 / test 7,180 고정). 조건 이름: `balanced_1000 tum_0500 tum_0200 tum_0100 tum_0050`.
공통 설정(팀 문서): ResNet-18, AdamW(wd 1e-4), lr 1e-3 (pretrained는 backbone 1e-4 / head 1e-3), cosine(min 1e-6),
batch 32, 3000 update, 100 update마다 val, best = val Macro-F1, seed 11/22/33/44/55.
Test는 학습 끝난 뒤 best checkpoint로 한 번만 평가한다 (튜닝 중에는 `--skip_test`).

## 데이터를 서버에 두는 법
1. tar 7개 + `SHA256SUMS.txt`를 NAS에 보관:  `/data/$USER/pathmnist_tar/`
2. 학습 job이 시작될 때 `scripts/prep_data.sh`가 노드 로컬 `/local_datasets/$USER`로 복사 → sha256 검증 → 해제까지 자동으로 한다
   (노드마다 `/local_datasets`가 따로라서 처음 배정되는 노드에서 한 번 수행됨, 약 몇 분).
3. 직접 풀어서 검증을 끝냈다면 `touch /local_datasets/$USER/pathmnist224_TUM_seed11/.ready` 로 건너뛸 수 있다.
- master 노드에서 해제/검증 금지, NAS(/data)를 학습 경로로 쓰지 말 것 (문서 규칙).

## 점검 (srun, `(capstone)` 환경)
```bash
cd /data/$USER/capstone
python train.py --loss ce --fake_data --steps 40 --eval_every 20 --img_size 64
python train.py --loss ldam_drw --fake_data --steps 40 --eval_every 20 --img_size 64
python train.py --loss cdb_ce --fake_data --steps 40 --eval_every 20 --img_size 64
python train.py --loss ldam_drw --cond tum_0050 --steps 200 --eval_every 100 --seed 11 --skip_test   # 진짜 데이터 (데이터 준비 후)
rm -rf results/*
```

## 본 실험 (master에서)
```bash
cd /data/$USER/capstone
bash scripts/submit_all.sh                         # balanced_1000 + tum_0050, scratch(B1)
bash scripts/submit_all.sh "tum_0200 tum_0100"     # 다른 조건
bash scripts/submit_all.sh "tum_0050" --pretrained # ImageNet pretrain (B2)
python aggregate.py results      # summary.csv, summary.md, plot_*.png
```
결과는 `results/<scratch|imagenet>_<aug>/<cond>/<loss>/seed*.json`.

## 메모
- 파티션 `batch_ce_ugrad`는 튜토리얼 4의 표 기준. `show-assoc`로 내 계정 파티션 확인.
- 기본 지표: Macro-F1(주), Accuracy, Balanced Acc, Macro-AUROC, 클래스별 F1/Recall (TUM 별도 출력).
- 본 실험 방법: `ce`(공통 baseline), `ldam_drw`(비교 축), `arce`(주 실험). `ldam`, `cdb_ce`는 참고용.
- ARCE: 스터디 PPT 8번 슬라이드 식 13, 14. 이 실험은 update 기준이라 "에폭" = validation 1회(100 update), E = 30.
  F1이 0인 클래스는 gamma 계산에서 하한 0.01. floor 결과 2는 1로 자름. 식 14 분모는 논문 원문 대조 필요 →
  gamma 최소/평균/최대를 로그와 결과 JSON(`history[].loss_state`)에 기록. 분석 모드: `--arce_mode only_n|only_f1|no_beta|fixed_exp`.
- 노드 고정: 로컬 디스크 여유가 있는 moana-y4만 사용 (`run_loss.sh`의 `#SBATCH -w moana-y4`).
- 라이브러리 버전 고정: srun 노드에서 `pip freeze > requirements.txt`.
- CDB-CE의 정규화/하한(min_w)은 임시 기본값 — 팀 하이퍼파라미터 표와 맞출 것. val로 가중치를 만들고 같은 val로 best를 고르는 문제는 열린 질문.
- DRW 시작 `--drw_frac 0.8`, LDAM `max_m=0.5, s=30`은 LDAM 논문 기본값 (팀 표와 맞출 것).
- 시작 모델 규칙: 조건/방법마다 같은 사전학습 체크포인트에서 독립 시작 (이전 조건의 모델 재사용 금지) — 이 코드는 매 run이 새로 시작함.
- B0(증강 없음): `--aug none`.
