# 보민 코드 (LDAM-DRW, ARCE)

세라프에서 실제로 돌린 코드를 그대로 옮긴 것이다. 팀 공통 코드(`code/save_run.py`)와는 따로 있다.

- `pathmnist/` PathMNIST-224 TUM 희소 실험 (CE, LDAM-DRW, ARCE, CDB, CE+DRW)
  - `train.py` 학습, `common/` 데이터·지표·모델, `losses/` 손실 함수, `scripts/` sbatch 스크립트
  - `aggregate.py`, `ablation.py`, `seesaw.py`, `curves.py`, `team_plots.py`, `limits_analysis.py`, `limits_extra.py` 결과 분석
  - 대시보드에 올린 결과는 `--epochs 30 --warmup_steps 200 --rot90 --bs 64 --lr 3e-4 --amp_dtype fp16 --cos_head --save_logits --tag e30_logits` 로 돌린 run이다 (run.json의 config 참고)
- `lt_cifar/` CIFAR-10-LT 한계 검증 (공식 LDAM-DRW 코드 기반, MIT 라이선스는 `lt_cifar/LICENSE`)
  - 재현(L1), DRW 시점·margin 민감도(L2), ARCE·CDB 비교(A1), ARCE 붕괴 개입 실험(`scripts/run_iv.sh`, `aggregate_iv.py`)

실행 방법은 `pathmnist/README.md`, `lt_cifar/README.md`. Seraph 규칙(AGENTS.md 0번)을 지킨다.
