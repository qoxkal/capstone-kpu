# 희소 클래스 돌리기: Balanced Softmax(+색 증강)·CE·WCE·CB 평가 결과

`code/v2/train.py`로 학습한 뒤 `code/bomin/ext_val/eval_extval.py`로 평가한 run별 JSON이다. 해석과 표는 `docs/experiments/rare_rotation_20261111/README.md`.

| 폴더·파일 | 내용 |
|---|---|
| `balanced_softmax_P2-cos/` | Balanced Softmax 27개(9클래스 × 시드 11·22·33) 평가 JSON |
| `ce_P2-cos/` | CE 기준선 27개 평가 JSON |
| `balanced_softmax_P2-cos-sj-strong/` | Balanced Softmax + 색 증강(sj_strong) 45개 평가 JSON (시드 11·22·33은 job 219106~219108, 시드 44·55는 job 219158~219160). 선택 규칙 2단계(후보 5시드)용 |
| `balanced_softmax_P2-cos-sj-strong_CMOadj_x1/` | Balanced Softmax + 색 증강(sj_strong) + 희소 클래스 붙이기(CMOadj_x1: `--cutmix --cutmix-source rare --cutmix-prob 0.5 --cutmix-bs-counts effective`) 27개 평가 JSON (9클래스 × 시드 11·22·33). 학습 기록은 `results/hyeona/balanced_softmax/*_CMOadj_x1_*`. 비교 요약은 `summary_cmoadj_{ext_val,val_select}.csv`(기준: 같은 색 증강의 BS, 같은 (클래스, 시드) 27쌍) |
| `balanced_softmax_P2-cos-sj-strong_CMOadj_x1_p0.1/` | **추가 탐색(시드 11 하나, 3조건 MUS·STR·TUM)**: CMOadj_x1에서 붙이는 확률만 0.1로 낮춘 평가 JSON 3개 (`--cutmix-prob 0.1`, 나머지 동일). 학습 기록(run.json)은 올리지 않았다. 기준선·확률 0.5와의 비교는 `summary_cmoadj_p01_seed11_ext_val.csv`. 시드 하나라서 설정을 고르는 근거로 쓰지 않는다. 최종 test는 쓰지 않았다 |
| `wce_P2-cos/` | Weighted CE 27개 평가 JSON (job 218984~218986) |
| `cb_P2-cos/` | Class-Balanced 27개 평가 JSON (job 218987~218989) |
| `summary_{ext_val,val_select,val_select_cs}.csv` | 위 다섯 폴더와 `reports/bomin/rare_rotation/{ldam_drw_P2-cos,ldam_drw_P2-cos-sj-strong,ce_drw_P2-cos}/`를 `summarize.py`로 요약한 표 (평가별, 방법별 9클래스 recall·평균) |

학습 기록은 `results/hyeona/{balanced_softmax,ce,wce,cb}/`(P2-cos, `*_0050_*`)에 있다. WCE·CB는 TUM 외 8개 클래스 × 3시드(각 24개)이고, TUM은 예전에 학습한 기록을 그대로 썼다. BS + 색 증강(sj_strong)은 9클래스 × 시드 5개(11·22·33·44·55) 45개가 `results/hyeona/balanced_softmax/`(`*_P2-cos-sj-strong_*`)에 있다.
모두 마지막 체크포인트(update 4200)이며 평가는 원래 val, 색 변화 val, 추가 val(`ext_val`)이다. 최종 test가 아니다.
점수 파일(`logits/*.npz`)과 체크포인트는 서버에만 있고 올리지 않았다.
이 조건에서 `tum_*` 열은 TUM 클래스 값이며 희소 클래스 성능이 아니다.

재현: `python3 code/bomin/rare_rotation/summarize.py --json-dir reports/hyeona/rare_rotation/balanced_softmax_P2-cos reports/hyeona/rare_rotation/ce_P2-cos reports/hyeona/rare_rotation/wce_P2-cos reports/hyeona/rare_rotation/cb_P2-cos reports/hyeona/rare_rotation/balanced_softmax_P2-cos-sj-strong reports/bomin/rare_rotation/ldam_drw_P2-cos reports/bomin/rare_rotation/ldam_drw_P2-cos-sj-strong reports/bomin/rare_rotation/ce_drw_P2-cos --split ext_val --baseline "ce P2-cos"`

표의 기본 비교(`summary_*.csv`, 대시보드)는 모든 방법에 있는 시드 11·22·33만 쓴다. 시드 44·55는 최종 후보 2개의 5시드 비교(선택 규칙 2단계)에만 쓴다.
혼동행렬과 클래스별 평가 장수(`n_true`)는 `reports/hyeona/confusion/`에 있다 (`code/bomin/ext_val/confusion.py`, ext_val 기준, 탐색용).
