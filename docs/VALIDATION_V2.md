# 검증 기록 v2

실행한 검사와 실행하지 못한 검사를 나눠 적는다. **코드 구현 완료는 실제 성능 검증 완료가 아니다.**

| 상태 | 필요한 증거 | 현재 |
|---|---|---|
| 코드 구현 완료 | 필수 CLI·모듈, 합성/CPU 테스트, legacy 회귀 검사 | 완료 (§2) |
| 데이터 준비 완료 | 실제 전달본 검증, 확정 manifest, 각 서버 사본 대조 | 전달본·manifest는 한 PC에서 확인. **서버 사본 대조는 아직** |
| GPU smoke 완료 | 할당 노드에서 CE/B/C 짧은 실행, AMP·메모리·경로·노출 로그 | **아직** (§3 체크리스트) |
| 프로토콜 동결 | config·비교 명세·선택 규칙 해시와 변경 이력 | **아직** (팀 승인 후 태그) |
| 본 실험 완료 | 실제 run 레코드, 평가 artifact, 통계 결과 | **아직** |

## 1. 추가·수정한 파일

수정(기존 파일, 16개): `.github/pull_request_template.md`, `.github/workflows/{dashboard,validate}.yml`, `.gitignore`, `AGENTS.md`,
`PATHMNIST_SPLITS_README.md`, `README.md`, `requirements.txt`, `results/README.md`, `code/save_run.py`,
`tools/{build_dashboard,collect,import_csv,make_viz,validate}.py`, `tools/dash_template.html`.

새 파일: `code/v2/` (ids, config, manifests, plans, sampling, rng, data, model, augment, losses, metrics, calibrate,
results, selection, stats, train, evaluate), `configs/` (protocol_p2, protocol_p2_cos, data_pm224_v2, experiments_v2,
comparisons_v2), `data_manifests/pm224_v2_p11/` (전달본 증거 사본, metadata, val_roles, subsets r011·r101–r105, overlap,
verification 보고서), `docs/` (BASELINE_V2, DATA_V2, RESULT_SCHEMA_V2, RUNBOOK_V2, VALIDATION_V2),
`tools/{build_data_v2,check_data_v2,build_exposure_plan,select_v2,stats_v2}.py`, `scripts/seraph/{prep_data_v2.sh,run_v2.sbatch}`,
`tests/` (12개 v2 테스트 파일 + 공용 도우미 `v2_fixtures.py`, `v2_records.py`), `requirements-test.txt`.

보존(바꾸지 않음): `code/hyeona/**`, `code/bomin/**`(LDAM·ARCE는 경로로 불러 그대로 사용), `code/pathmnist_manifest_dataset.py`,
`tools/prepare_pathmnist_splits.py`, `tests/test_splits.py`, `results/` 결과 파일 전부. `tools/collect.py`의 `REFERENCE`도 그대로 두었다
(바꾸면 legacy run의 칩 표시가 바뀌므로). v2 run은 legacy 표와 섞지 않는 별도 묶음으로 수집한다.

## 2. 실행한 검사 (2026-10-29, Windows 11, Python 3.13.2, `requirements-test.txt` 조합 + torch 2.7.1+cpu)

`cd tests && python -m unittest discover -v` → **87개 통과, 실패 0, 건너뜀 0** (약 10분, 대부분 합성 이미지 캐시 생성).
이 PC에서는 symlink를 만들 수 있어 링크 이동·외부 링크 거부 테스트도 실제로 실행됐다.

| 테스트 파일 | 개수 | 확인하는 오류 (요청서 §10 번호) |
|---|---|---|
| `test_splits.py` (기존) | 6 | 기존 분할 도구 회귀 |
| `test_data_v2.py` | 15 | r011 보존·포함 관계·비TUM 고정·overlap 대칭(1), val 역할 분할·test 고정·환자 미확인(2), 링크 이동·외부 링크·stale 캐시(3), 잘못된 열·라벨·중복·순위·stale manifest·픽셀 손상 |
| `test_generated_manifest_v2.py` | 9 | 조건 밖 부모, slot 누락·중복, 버전 충돌, 같은 ID 내용 변경, provenance(val/test·조건 밖 TUM), fixture 전용 복사(5), 시도 한도 |
| `test_exposure_plan.py` | 5 | 8000+kn, x1=A, B/C 같은 plan·slot 순서(4), drop_last·resume cursor, plan 해시 변조 |
| `test_metrics_v2.py` | 7 | sklearn과 대조, TUM→NORM이 비TUM F1에 반영, Brier>1·NLL>1, ECE 구간 경계, AP 동점, NaN·결측 클래스(9) |
| `test_calibrate_v2.py` | 5 | τ=0·T=1 항등, T>0 argmax 보존, LA 희소 클래스 방향, 동점 작은 τ, fitting API에 test 자리 없음(10) |
| `test_results_v2.py` | 6 | epochs 없는 schema 2, schema 1 호출 유지, 의미 변화마다 다른 run_uid, 정확한 복사 vs 충돌, evaluated 덮어쓰기 금지, NaN(11) |
| `test_collect_v2.py` | 3 | schema 1+2 혼합, v2 metadata 보존, 같은 uid 충돌 실패, audit replicate |
| `test_selection_v2.py` | 5 | test 지표 미사용, 동점 작은 k, 불완전 후보·guard, 유효 후보 없음, 잠금 후 변경 실패(13) |
| `test_stats_v2.py` | 8 | 쌍 유지 bootstrap, Holm 단조, 비열등성 방향, 퇴화 입력, 가족 축소 금지, 다른 프로토콜 비짝짓기, McNemar ID 정렬(12, 14) |
| `test_dashboard_v2.py` | 3 | 기존 snapshot build, checkpoint별 viz 이름, 공개 payload 비공개 정보 거부(15) |
| `test_training_v2.py` | 10 | lr 0/199/200/4199·DRW 3359/3360(7), 프로토콜 동결, CB·WCE 식, cosine scale 1회·LDAM margin(8), init RNG 분리, Mixup 질량·기여량(6), AMP skip 감지, resume 일치 |
| `test_null_v2.py` | 5 | A≡B×1, B≡C(복사), D는 Mixup만 다름, 가드, train→evaluate(raw/ts/la) 전이·test 미접근 |

AMP skip 판정 근거: 이 torch(2.7.1)에서 CPU GradScaler로 inf gradient를 넣으면 step을 건너뛰고 scale이 줄어드는 것을 확인했다.
CUDA fp16에서의 실제 동작은 GPU smoke에서 다시 확인해야 한다.

legacy 회귀:
- 기존 `tests/test_splits.py` 6개 통과 (변경 전·후 모두).
- `tools/collect.py` 출력의 legacy run 250개가 변경 전과 같음 (필드 이름 `source` → `result_source`만 다름).
- `tools/validate.py results` 통과. 기존 결과 파일 138개 SHA256 변경 없음.
- 기존 snapshot으로 대시보드 빌드 성공. 내장 브라우저에서 legacy 6개 탭과 새 "baseline v2" 탭을 열어 콘솔 오류 없음,
  v2 필터 변경 동작 확인 (합성 v2 레코드 41개로 만든 데모 페이지).

실데이터(전달본) 검사 — 한 PC, `data_manifests/pm224_v2_p11/verification/check_2026-10-29_local_pc.json`:
- tar 7개 SHA256 일치, tar 안의 모든 경로·링크가 `pathmnist224_TUM_seed11/` 안.
- PNG 26,184장 전부 디코딩 RGB SHA256 = manifest.
- manifest 논리: 6개 subset, 비TUM 8,000장 고정, test 7,180, val 역할 6,000 / 1,998 / 2,006.

실데이터 경로 smoke (같은 PC, CPU, 결과 레코드 없음): 전달본 PNG로 `code/v2/train.py --smoke-updates 4`를 FIXTURE 프로토콜
(tiny_cnn, 224px 입력, P2 아님)로 실행. r101/tum_0050 학습 8,050장과 val_select 6,000장을 픽셀 해시 확인과 함께 캐시했고,
A(x1, 8,050 항목)와 B(x4, 8,200 항목)가 4 update·검증 2회를 마쳤다 (skipped=0, B는 같은 캐시 재사용). 작은 모델·4 update라
성능 수치에는 의미가 없으며, ResNet-18·GPU·AMP 경로는 이 smoke에 포함되지 않는다.

## 3. 실행하지 못한 검사와 필요한 입력

| 검사 | 막힌 이유 | 필요한 입력·절차 |
|---|---|---|
| 공식 NPZ 대조 (`--npz`) | 공식 `pathmnist_224.npz` 없음 | NPZ를 받아 `tools/check_data_v2.py --npz` (계산 노드) |
| 각 서버 사본 확인 | 서버 접근 없음 (AI 실행 금지 규칙) | 각자 `scripts/seraph/prep_data_v2.sh` |
| GPU smoke | GPU 없음 | `docs/RUNBOOK_V2.md` §2. 아래 표를 채운다 |
| ImageNet 가중치 해시 | (해결) 현아·보민·철민이 각자 확인 (10/29) | `configs/verified_weights.json`. 학습 전·결과 검사 때 대조 |
| 생성본(C) 실데이터 | 생성본 없음 (생성 엔진은 범위 밖) | `generated_manifests/<ver>/<subset>/generated.csv` + `binding_<cond>.json` |
| Linux에서 링크 relocation 테스트 | 이 PC는 symlink 권한이 없어 skip | CI(Ubuntu)의 `test_data_v2.test_links_relocation_and_outside_rejected` |
| 서버 Python 3.11 + `requirements.txt` 조합 | 이 조합으로 테스트하지 않음 | 서버 환경에서 `cd tests && python -m unittest discover -v` |
| CI 실제 실행 | push 전 | 첫 PR에서 Actions 결과 확인 |

GPU smoke 기록표 (측정한 값만 적는다):

| 항목 | A (x1) | B (x4) | C (x4) |
|---|---|---|---|
| GPU / 드라이버 / torch.version.cuda | | | |
| skipped_steps (AMP) | | | |
| 140 update 시간 | | | |
| 최대 GPU 메모리 | | | |
| 같은 명령 2회 items_digest 일치 | | | |

## 4. null·정렬 절차

- CPU null test (자동): `tests/test_null_v2.py` — A ≡ B×1, B ≡ C(원본 복사, fixture_mode), D는 Mixup 스트림만 다르고 원본별
  label 기여량 = B 노출 횟수. 모델 해시·item/증강 trace·lr·best_step·val 지표·버린 항목 digest를 모두 비교.
- GPU null (수동): 같은 노드·같은 환경에서 B×4 smoke를 두 번 → `items_digest` 같음, 모델 차이는 cuDNN 비결정성 범위로 기록.
  서로 다른 GPU·라이브러리 버전 사이의 bitwise 재현은 보장하지 않는다.
- 정렬 실험: `docs/BASELINE_V2.md` §7.1 (S0–S3). 여러 요인이 함께 바뀌므로 '재현'이 아니라 차이의 분해로 보고한다.
