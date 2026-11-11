# 결과 형식 v2 (schema 2)

legacy(schema 1) 레코드는 그대로 읽으며 없는 정보를 추론해 채우지 않는다. schema 1은 v2 정식 비교에 넣지 않는다.
구현: `code/v2/results.py`(검사·저장), `code/save_run.py`(`schema=2` keyword 경로), `tools/validate.py`, `tools/collect.py`.

## 1. run 레코드 (`results/<owner>/<method>/<run_id>/run.json`)

| 필드 | 내용 |
|---|---|
| `schema`, `record_kind` | `2`, `"run"` |
| `status` | `trained` → `evaluated` / 종료 상태 `invalid_amp_skip`, `failed` |
| `run_uid` | 학습 정체성의 정규 JSON(정렬 키) SHA256 (아래 §2) |
| `experiment_key` | `run_uid`에서 코드 상태만 뺀 해시. 같은 key의 다른 uid = audit replicate |
| `run_id` | `{method}_{cond}_s{seed}_{subset}_{label}_{protocol_id}_{uid[:10]}` (사람이 읽는 이름, prefix 충돌 검사) |
| `owner`, `method`, `cond`, `scientific_condition`, `seed` | method ∈ `ce, wce, cb, ce_drw, ldam_drw, arce, balanced_softmax`. `balanced_1000` → `pool1000` |
| `data` | `data_version`, `pool_manifest_hash`, `subset_id`, `condition_manifest_hash`, `val_roles_hash`, `eval_manifest_hashes{val_select,val_cal,val_feedback,test}` |
| `treatment` | `label`(A, B_x4, C_x4, D_x4), `sample_source`, `exposure`, `plan_hash`, `mixup`, `gen_version`, `gen_manifest_hash`, `gen_binding_hash`, `loss_params`, `weight_basis` |
| `protocol` | `protocol_id`, `protocol_hash`, `budget_type="updates"`, `total_updates`, `successful_updates`, `attempted_steps`, `skipped_steps`, `checkpoints{best,last}`, `seed_policy` |
| `provenance` | code revision·dirty diff 해시, Python·torch·NumPy·CUDA·cuDNN, device, AMP, deterministic 설정, 가중치 SHA256, 초기 state 해시, `amp_skips`(`max_skips`: 허용 상한, `source`: 값을 읽은 곳, `updates`: AMP skip이 난 update 번호. skip이 없으면 빈 목록. `skipped_steps > 0`인 trained 레코드는 이 목록 길이가 `skipped_steps`와 같아야 함) |
| `validation` | `history`(140 update마다 val_select 지표, ARCE면 gamma 요약), `best_update`, lr 확인점 |
| `exposure` | item·증강·Mixup trace digest, TUM 노출 요약, drop_last로 버린 항목 수·digest |
| `artifacts.private` | 비공개 파일 이름 → SHA256 (경로는 넣지 않음) |
| `assessments` | test 평가 목록 (§3). `trained`이면 비어 있어야 함 |
| `config` | legacy 대시보드 칩용 요약 (opt, lr, wd, sched, aug, batch_size, total_updates, ckpt_rule, protocol_id, head). **epochs 없음** |
| `failure` | (종료 상태일 때) 이유·update |

검사 규칙: 필수 필드, 상태별 조건, `run_uid`·`experiment_key` 재계산 일치, 지표별 범위(비율 0–1, NLL≥0, Brier 0–2),
NaN/Infinity 금지, null이면 `undefined` 이유 필요, 절대경로(`/data/…`, `/local_datasets/…`, `C:\…`) 금지.

## 2. 정체성과 중복

`run_uid` = SHA256(정규 JSON{data 필드, treatment(label 제외), method, scientific_condition, protocol_hash, seed, code{revision, dirty_diff_hash}}).
owner·시간·출력 경로는 넣지 않는다.

- 같은 `run_uid`·같은 내용: 하나로 합친다. 같은 `run_uid`·다른 내용: `tools/collect.py`·`tools/validate.py`가 두 경로를 알려 주고 실패.
- 여러 owner가 같은 실험을 복사해도 새 반복이 아니다(같은 uid). 코드만 다른 재실행은 audit replicate로 표시하고 세지 않는다.
- 같은 `run_id`에 다른 `run_uid`면 저장 실패. `evaluated` 레코드는 덮어쓰지 않는다. 중단된 학습은 `--resume`로만 이어 간다.

## 3. assessment (test 평가, `code/v2/evaluate.py`만 추가)

| 필드 | 내용 |
|---|---|
| `checkpoint` | `best` / `last` |
| `postprocess` | `raw` / `la`(A에만) / `ts` |
| `split` | `test` |
| `eval_manifest_hash`, `sample_order_hash` | 평가 ID 목록·순서 해시 |
| `metrics` | §4 지표 + 혼동행렬 |
| `calibration` | LA: τ·grid·val_cal Macro-F1·priors / TS: T·val_cal NLL. `val_cal_hash` 포함 |
| `lock` | 선택 잠금 SHA256, `selection_id`, 비교 명세 SHA256, `scope` |
| `private_artifact` | `eval_<ckpt>_<pp>.npz`(sample_ids, labels, logits, 선택 features)의 이름·SHA256 |
| `parent_run_uid`, `assessment_id`, `created` | |

보정 assessment는 새 학습 seed가 아니다(같은 run의 다른 후처리). 같은 checkpoint·후처리·split은 한 번만.

## 4. 지표 정의 (`code/v2/metrics.py`)

입력: sample IDs, N×9 유효 logits(cosine head면 s×cos), labels. 공식 평가셋은 모든 클래스가 있어야 한다.

| 지표 | 정의 |
|---|---|
| acc | argmax 정답 비율 |
| per-class P/R/F1 | labels 0..8, zero_division=0, F1=2TP/(2TP+FP+FN) |
| macro_f1 | 9개 F1 평균 |
| non_tum_macro_f1 | 같은 9×9 혼동행렬에서 class 0..7 F1 평균 (TUM 정답 행을 버리지 않음) |
| balanced_acc | 9개 recall 평균 |
| tum_ap | y==8, softmax[:,8]의 average precision (동점은 한 임계값) |
| nll | −mean log_softmax[y] |
| brier | mean Σ_c (p−onehot)², 0..2 |
| ece15 | top-label confidence, 같은 폭 15구간 [0,1/15], (1/15,2/15], … |
| errors | nontum_to_tum, norm_to_tum, tum_to_norm 개수 |

## 5. 비교 가능성

`tools/stats_v2.py`는 `configs/comparisons_v2.json`의 `pair_fields` 중 `allowed_differences` 밖의 값이 모두 같은 run끼리만 seed로 짝짓는다.
Linear vs cosine, 서로 다른 평가 역할, last vs best는 기본적으로 비교하지 않는다. 대시보드도 seed 번호만으로 다시 짝짓지 않는다.

## 6. 분석·잠금 레코드 (`results/analysis/`)

- `selection_lock_<id>.json`: `record_kind="selection_lock"`, `status`(`locked`/`no_eligible_candidate`), 규칙, 후보별 평균·제외 이유,
  `selected`, `inputs_hash`, `protocol_hashes`, `preregistration`(사전등록이 완전하지 않다는 상태 표기).
- `<registry_id>.json/.md`: `record_kind="analysis"`, J1–J4 결과(쌍, Δ, SD, CI, p, Holm p, 판정), 부분집합 표, 보조 분석.
