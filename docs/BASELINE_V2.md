# Baseline v2 제안서: TUM 50장 조건에서 "노출량"과 "새 변형"의 효과 분리

- 작성일: 2026-10-29 · 상태: **채택 설계 v2.0 (코드 구현 반영, 팀 검토 전)** · 대상 브랜치: `baseline-v2` → PR로 `main` 병합
- 표기: **[확인]** = 저장소 코드·결과·전달본에서 직접 확인한 사실, **[제안]** = 이 문서의 권고, **[결정 필요]** = 팀이 정해야 할 것
- 관련 문서: 데이터 `docs/DATA_V2.md`, 결과 형식 `docs/RESULT_SCHEMA_V2.md`, 실행 순서 `docs/RUNBOOK_V2.md`, 검증 기록 `docs/VALIDATION_V2.md`

## 변경 이력: 원 제안서 → 구현 (연구 프로토콜 변경 제안 포함)

아래는 개발 요청서(`LLM_DEVELOPMENT_REQUEST.md` §0.2)와 구현 과정에서 원 제안서(이 문서의 §0–§11)를 바꾼 점이다.
**특히 1번(주 분석 checkpoint)은 연구 프로토콜의 변경 제안이므로 팀이 명시적으로 승인해야 한다.** 개발자가 암묵적으로 정하지 않도록
`configs/comparisons_v2.json`의 `checkpoint` 필드에 고정했다.

| # | 항목 | 원 제안 | 채택(구현) | 근거·영향 |
|---|---|---|---|---|
| 1 | H2 주 분석 checkpoint | best-val 위주 | **raw last@4200**이 주 분석. best-val은 같은 최대 예산의 사용 성능으로 따로 보고(`J3_best`, 가족 밖) | 노출 계획이 같은 B/C는 같은 update 수에서 비교해야 노출 효과가 섞이지 않음 |
| 2 | checkpoint 저장 | best | best(검증 Macro-F1, strict >, 동점이면 먼저)와 last 둘 다 저장 | 1번을 위해 |
| 3 | k*·최종 후보 선택 | val_select 기준 | last@4200의 val_select TUM F1 시드 평균 최대, 같은 조건 A 대비 비TUM Macro-F1 1%p 넘게 떨어지면 제외, 동점은 작은 k → loss 순서, 잠금 후 재선택 금지 | `tools/select_v2.py` |
| 4 | 실행 식별 | method에 처리 포함 가능 | `method`=손실만. A/B/C/D는 `sample_source`·`exposure`·`mixup`에서 표시. `run_uid`=정규 JSON SHA256 | `docs/RESULT_SCHEMA_V2.md` |
| 5 | 통계 | 부트스트랩 CI + Wilcoxon | 비교 명세(registry) J1–J4 고정. 주 p=단측 paired t, CI=쌍 재표본 부트스트랩 10,000회, 비열등성 '네 지표 모두'는 intersection-union, Holm, Wilcoxon은 민감도, McNemar는 보조. 가족이 미완료면 pending | `tools/stats_v2.py` |
| 6 | H0 | 새 학습기 vs 기존 결과 | (a) 데이터 동일성: r011 = 전달본 순서임을 adapter가 검사 (b) 성능 정렬 실험(§7.1)은 여러 요인이 바뀌므로 별도 보고 | 섞어서 '재현'이라 하지 않음 |
| 7 | Mixup(D) | α=0.2 | 배치당 scalar λ~Beta(0.2,0.2), 배치 내 완전 순열(같은 클래스·자기 자신 쌍 가능), soft CE, **CE에서만**. 원본별 label 기여량 로그 | 다른 손실과의 결합은 unsupported로 거부 |
| 8 | 대시보드 | collector 정도 | collector·validator·템플릿·viz·workflow 모두 수정. legacy 탭은 그대로, v2는 별도 탭, 시드 번호만으로 짝짓지 않음 | |
| 9 | 부분집합 | subset-seed 101–105 | r011 = 전달본 TUM 순서 그대로. r101–r105 = TUM 1,000장의 source_index 오름차순에 `PCG64(SeedSequence([seed, 8]))` 순열. 커밋된 `tum_order.json`이 정답 (NumPy 2.3.5로 생성) | numpy 버전이 바뀌어도 다시 쓰지 않음 |
| 10 | val 역할 | 60/20/20 층화 | 클래스별 source_index 오름차순 → `PCG64(SeedSequence([7, class_id]))` 순열 → select=floor(0.6N), cal=floor(0.2N), feedback=나머지 (실데이터: 6,000 / 1,998 / 2,006) | |
| 11 | 1,000장 참조선 | subset마다? | `balanced_1000` → 과학적 조건 `pool1000`, 프로토콜별 한 벌(시드 10). subset 수만큼 복제해 세지 않음 | P2-cos 후보가 최종이면 P2-cos 참조선·대조군이 따로 필요 |
| 12 | AMP | fp16 | CUDA fp16 + GradScaler. overflow로 step을 건너뛰면 strict 규칙상 `invalid_amp_skip`으로 종료·보존(비교 제외). `init_scale`을 설정에 기록 | **GPU smoke에서 첫 update skip 여부를 반드시 확인** (torch 기본 init_scale에서 초기 skip이 흔함). 생기면 새 protocol_id로 정책을 정해야 함. **개정(2026-10-31 제안, 2026-11-01 상한 확정)**: WCE·CB·LDAM-DRW가 학습 초반에 skip을 일으켜 invalid가 된 것이 확인되어, skip을 `configs/amp_skip_policy.json`의 상한(`max_skips`)까지 허용하고 건너뛴 step은 `total_updates`에 세지 않는다(성공한 update 4200회). 상한은 프로토콜 해시 밖에 두고(`verified_weights.json`과 같은 방식) run.json `provenance.amp_skips`에 상한과 건너뛴 update 번호를 남긴다. skip이 0인 run은 기존과 같다. protocol_id는 P2·P2-cos를 유지하고 이 개정을 이력으로 남긴다(박현아 결정 2026-10-31, 프로토콜 담당 확인은 PR #10 리뷰 기록 참조). 이유: 기존 CE 결과와 같은 id로 짝 비교하고 J1–J4에 WCE·CB가 그대로 들어가게 하기 위함. 대신 같은 해시 안에 "skip 없음"과 "skip 허용" run이 섞이므로 구분은 `provenance.amp_skips`로 한다. 상한 10은 2026-11-01 실측(tum_0050·r101, 10개 run, 관찰 최대 4회)으로 확정했고 근거와 이력은 `configs/amp_skip_policy.json`의 history에 있다 |
| 13 | train/test 분리 | test는 한 번 | `train.py`는 test를 열지 않음. `evaluate.py`는 선택 잠금을 확인한 뒤에만 test 평가 | 이미 test를 여러 번 본 사실은 그대로 보고 |
| 14 | 가중 손실 + 반복 | WCE만 basis 명시 | WCE·CB·CE+DRW·LDAM·ARCE 모두 exposure>1이면 `--weight-basis unique|items` 필수 (요청서보다 엄격) | 주 비교에 자동 결합하지 않기 위함 |
| 15 | LA 보정 | A 모델 | LA는 A(raw CE, k=1)에만, val_cal에서 τ∈{0,…,2} Macro-F1 최대·동점 작은 τ. TS는 val_cal NLL, T grid 201개(1 포함) | `code/v2/calibrate.py` |
| 16 | 데이터 풀 | 새로 뽑기 → 전달본 | 전달본 `pathmnist224_TUM_seed11` 풀을 그대로 사용 (§4.0) | tar 7개 SHA256·내부 경로와 PNG 26,184장 픽셀 해시를 한 PC에서 확인. 서버 사본은 각자 확인 |
| 17 | TUM 200장 CE 기준선 | tum_0050 중심 | 실험 계획에 `A-200`(CE, tum_0200, r101, 시드 5개) 추가. 다른 방법은 4주차에 유망 방법만. 통계 비교 명세(J1-J4)에는 넣지 않음 | 10/29 팀 합의 (`configs/experiments_v2.json`) |
| 18 | ImageNet 가중치 해시 위치 | PR #5에서 `configs/protocol_p2*.json`의 `model.weights_sha256`에 기록 | 프로토콜에는 `null`로 두고 `configs/verified_weights.json`으로 옮김. `code/v2/train.py`가 학습 전에, `tools/validate.py`가 결과 검사 때 `provenance.weights_sha256`과 대조해 다르면 중단·실패 | `weights_sha256`이 의미 해시에 들어가 P2 해시가 `eda76245…` → `184c6532…`로 바뀌면서, 같은 가중치로 학습한 기존 run 10개(철민, pool1000·A 시드 11–55)를 평가·선택에 쓸 수 없게 되는 문제를 막음. P2 해시는 `eda76245…`, P2-cos는 `3fdb9ef8…`로 유지(테스트로 고정). 10/29 팀 결정 A |

팀 담당자 배정(§6)은 원 제안이며, 실제 담당과 검토자는 사람이 확정한다. 이 문서는 특정 팀원이 승인·검수했다고 기록하지 않는다.

---

## 0. 한 쪽 요약

**핵심 질문.** 학습용 TUM 원본이 50장일 때, 생성 증강(C)이 같은 노출 계획의 원본 반복(B)보다 TUM 성능을 더 올리는가? 그 차이는 다른 50장 묶음(부분집합 r101–r105)에서도 같은 방향인가?

**v2에서 고정하는 다섯 가지.**

| # | 결정 | 이유 |
|---|---|---|
| 1 | 데이터 버전 `pm224_v2_p11`: **기존 전달본 `pathmnist224_TUM_seed11`의 클래스별 1,000장 풀을 그대로 사용**하고, TUM 순서만 기존(r011) + 새 5계열(r101–r105)로 확장 | 기존 전달본에 원본 인덱스·픽셀 해시·재생성 코드가 있어 재현·추적 가능(§4.0). 기존 결과와 데이터가 이어짐 |
| 2 | 프로토콜 `P2`: ImageNet ResNet-18 + Linear, AdamW 3e-4, batch 64, **4,200 update 고정** | 현재 결과는 epoch 기준이라 조건마다 update 수가 다름(아래 §2) |
| 3 | B와 C는 **같은 "항목 목록"**(원본별 k개 슬롯)을 쓰고, 슬롯 내용만 다름 | 같은 학습 시드에서 배치 순서까지 짝지어져 C−B를 쌍 비교로 볼 수 있음 |
| 4 | 공식 val을 `val_select 60 / val_cal 20 / val_feedback 20`으로 고정 분할 | 체크포인트 선택·보정·ARCE 피드백의 데이터 재사용 차단 |
| 5 | 모든 결과에 `data_version / subset_id / protocol_id / exposure / gen_version`을 기록 | 현재 `run_id`로는 부분집합이 다른 run이 같은 이름으로 덮임 |

**팀 분담(§6).** 현아 = 데이터 v2·손실 기준선(A 계열), 철민 = 공통 학습기 v2·노출 계획·증강(B/C/D), 보민 = 평가 v2·단계적 학습(DRW/LDAM/ARCE)·통계 판정. 각 트랙의 산출물은 **다른 팀원 1명이 정해진 검증 절차로 확인**한 뒤에만 다음 단계 입력으로 씁니다.

---

## 1. 연구 질문과 사전 등록 가설

| ID | 가설 | 비교 | 판정 지표 |
|---|---|---|---|
| H0 | (재현) 새 학습기에서 A가 기존 결과와 같은 수준 | A(v2) vs 기존 hyeona CE tum_0050 | TUM F1, Macro-F1 |
| H1 | TUM 노출을 늘리면 TUM Recall이 오른다 | B×k vs A | TUM Recall, 비TUM→TUM 오탐 |
| **H2 (주 가설)** | 같은 노출에서 생성 변형이 반복보다 낫다 | **C×k vs B×k (쌍 비교)** | **TUM F1** (보조: TUM Recall, AP) |
| H3 | H2가 부분집합에 무관하다 | r101–r105 각각의 C−B 부호 | TUM F1 차이의 부호·크기 |
| H4 | 생성 증강이 저비용 증강보다 낫다 | C×k vs D×k(Mixup) | TUM F1 |
| H5 | 생성 증강과 학습 기법이 더해진다 | C×k + 기법 vs C×k, vs A + 기법 | TUM F1, 비TUM Macro-F1 |
| H6 | 위 이득이 다른 클래스를 해치지 않는다 | 모든 비교 | 비TUM Macro-F1, NORM↔TUM 혼동 |

> 주장 범위: "TUM 라벨 50장"이 아니라 **"학습용 TUM 원본 50장, 검증 라벨은 별도 사용"** 조건의 결과임을 모든 보고서에 명시합니다.

---

## 2. 저장소 현황 진단 (첨부 ZIP 기준)

| # | 확인한 사실 | 근거 파일 | v2에서의 영향 |
|---|---|---|---|
| D1 | **[확인]** 기존 run은 30 epoch 기준이라 update 수가 조건마다 다름: tum_0050 3,750 / tum_0100 3,780 / tum_0200 3,840 / tum_0500 3,960 / balanced_1000 4,200 (현아, floor(n/64)×30). 보민은 ceil(n/64)×30 | `results/hyeona/csv/*.csv`의 `total_updates`, `code/bomin/pathmnist/train.py` | 희소 조건이 기준선보다 최대 약 11% 적게 학습됨. v2는 4,200 고정 |
| D2 | **[확인]** 보민 결과는 scratch(`pretrained: false`) + cosine head(s=30), 현아는 ImageNet + Linear | `results/bomin/ce/*/run.json`의 config, `code/hyeona/model.py` | 두 결과를 같은 표에서 직접 비교하면 안 됨. LDAM은 cosine-head CE 대조군 별도 필요 |
| D3 | **[확인]** CB β 기본값이 코드마다 다름(현아 train 0.9999, CSV run 0.999 / 보민 `--drw_beta` 0.9999) | `train_path_v6.py`, `bomin/.../train.py` | v2는 β=0.999로 고정하고 config에 기록 |
| D4 | **[확인]** 현아 WCE(p=1)는 "샘플 평균 가중치=1"로 정규화하지만, `nn.CrossEntropyLoss(weight=…)`의 mean은 배치 가중치 합으로 나누므로 상수 배율이 상쇄됨 → 제안서의 \(w_c=N/(Cn_c)\)와 **학습상 동일** | `train_path_v6.py` wce 부분 | 기존 WCE를 v2 A-WCE로 이어 쓸 수 있음(데이터·프로토콜만 바꿔 재실행) |
| D5 | **[확인]** `tools/prepare_pathmnist_splits.py`가 pool-seed/subset-seed 분리, 포함 관계, SHA256, PNG 풀, hardlink 폴더를 지원. 단 난수 규칙이 `SeedSequence([seed, c, 0])` 후 `[seed, c, 1]`로 재정렬이라 **기존 전달본(`SeedSequence([11, c])` 한 번)과 다른 이미지를 뽑음**. 파일명도 다름(`00000029.png` vs `train_000029.png`) | 해당 파일, 기존 전달본 `rebuild_from_official_npz.py` | 풀은 기존 전달본을 쓰고, 이 도구는 subset manifest 생성 로직만 참고 |
| D12 | **[확인]** 기존 전달본 `pathmnist224_TUM_seed11`에 `selection_indices.json`(클래스별 1,000개 순서), 원본 인덱스·픽셀 SHA-256이 든 manifest, `rebuild_from_official_npz.py`, `verify_dataset.py`가 있음. 저장소 README의 "기존 1,000장의 원본 인덱스가 없다"는 설명은 **사실과 다름** | 전달본 tar part01·07 | v2 풀로 채택(§4.0) |
| D6 | **[확인]** subset-seed는 TUM뿐 아니라 9개 클래스의 순서를 모두 섞음. 1,000장 클래스는 집합은 같지만 `PathMNISTManifestDataset`의 샘플 순서가 subset마다 달라짐 | `make_pools`, `pathmnist_manifest_dataset.py` | 같은 학습 시드라도 부분집합마다 배치 순서가 달라짐 → v2 로더는 train 샘플을 (class, source_index)로 정렬 |
| D7 | **[확인]** 부분집합마다 도구를 다시 돌리면 같은 PNG 풀(train 9,000 + val/test 전체)이 5번 저장됨 | `generate(... export_png=True)` | 풀은 1회만 내보내고 부분집합은 manifest만 추가(§4.3) |
| D8 | **[확인]** `save_run`의 `run_id = {method}_{cond}_s{seed}[_{variant}]`, `collect.py`는 `(owner, run_id)`로 중복 제거 | `code/save_run.py`, `tools/collect.py` | subset·데이터 버전이 다르면 **먼저 읽힌 run 하나만 남고 나머지는 조용히 버려짐** |
| D9 | **[확인]** `compute_metrics`에 NLL·Brier·ECE·balanced accuracy·비TUM Macro-F1이 없음. `REFERENCE`에 pretrained/head/total_updates 없음 | `save_run.py`, `collect.py` | 평가 v2에서 확장 |
| D10 | **[확인]** `tests/test_splits.py`(테스트 6개)는 ZIP에 있으나 CI(`validate.yml`)에서 실행되지 않음. 이번 검토 환경에는 numpy가 없어 **직접 실행하지 못함** | `.github/workflows/validate.yml` | CI에 unittest 단계 추가 |
| D11 | **[확인]** `.gitignore`가 `data/`, `datasets/`를 제외함 | `.gitignore` | 작은 manifest를 GitHub에 올리려면 `data_manifests/`처럼 다른 이름을 써야 함 |

---

## 3. 제안서에 대한 질문과 권고 답

팀 회의에서 아래 질문에 답을 확정하면 v2가 동결됩니다. "권고"는 이 문서의 기본값이며, 이견이 없으면 그대로 채택합니다.

### 3.1 데이터

| Q | 질문 | 권고 답 | 결정자 · 기한 |
|---|---|---|---|
| Q1 | 기존 `pathmnist224_TUM_seed11` 결과를 v2와 같은 표에 둘 것인가? | **데이터는 같은 것(r011)으로 인정하되, 프로토콜이 달라 같은 표에는 두지 않음.** 각자 서버의 `SHA256SUMS.txt`가 §4.0의 값과 같은지 먼저 확인. 같으면 기존 run에 `data_version=pm224_v2_p11, subset_id=r011, protocol_id=P1-…`을 붙여 보관하고, v2 A·B는 P2로 새로 학습 | 전원 · 10/30 |
| Q2 | 부분집합 101–105의 "다른 50장"은 얼마나 달라야 하나? | 겹침을 허용하되 **실제 겹침 수를 표로 보고**(예: r101∩r102의 TUM 50장 중 공유 수). 기대값은 50×50/1000≈2.5장 | 현아 · 10/30 |
| Q3 | 생성 모델이 **다른 8개 클래스** 이미지나 외부 병리 데이터로 학습·튜닝된 가중치를 써도 되나? | 사전학습 가중치(공개 모델)는 허용하고 이름·버전을 기록. **TUM 추가 원본은 금지**. 비TUM 이미지를 생성 모델 미세조정에 쓰면 별도 변형(`gen_ft_nontum`)으로 표시 | 철민 제안, 전원 승인 · 11/1 |
| Q4 | 공식 val/train이 환자 단위로 분리되어 있는가? | 확인 전에는 "환자 독립"이라 쓰지 않음. MedMNIST의 split↔원본 파일명 매핑 CSV 존재 여부와 NPZ 대조를 현아가 확인(**[결정 필요]**: 매핑 파일이 없으면 `source_filename` 필드는 비움) | 현아 · 10/30 |
| Q5 | val_select의 TUM 수가 학습 TUM(50)보다 훨씬 많은데, "희소" 주장이 약해지지 않나? | 주 실험은 그대로 두고, **보조 분석**으로 val_select의 TUM을 50장으로 줄인 선택 규칙에서 결론(C−B 부호)이 유지되는지 확인 | 보민 · 11/20 |

### 3.2 프로토콜

| Q | 질문 | 권고 답 |
|---|---|---|
| Q6 | 4,200 update 고정이면 tum_0050의 A는 기존보다 450 update 더 학습한다. 기존 결과와 비교가 깨지지 않나? | 깨지는 것이 맞고 의도된 것. H0 재현 확인은 "같은 데이터·같은 시드에서 3,750 vs 4,200" 한 쌍으로만 하고, 이후는 v2끼리만 비교 |
| Q7 | 보민의 scratch + cosine head 결과는 버리나? | 버리지 않음. `protocol_id=P1b-scratch-cos`로 유지. v2의 LDAM-DRW는 P2(ImageNet) 위에서 **cosine-head CE·CE+DRW 대조군과 함께** 다시 실행 |
| Q8 | Seraph GPU 노드에서 ImageNet 가중치를 내려받을 수 있나? | 보민 메모상 인터넷 필요. **가중치 파일을 `/data/$USER/torch_home/`에 미리 두고 `TORCH_HOME`으로 지정**, 파일 SHA256을 `configs/protocol_p2.json`에 기록 |
| Q9 | AMP 형식: 보민 bf16, 현아 fp16 | P2는 fp16 + GradScaler 고정(제안서). bf16은 ablation으로만 |
| Q10 | 학습 시드가 같으면 B와 C의 배치 순서가 정말 같나? | 항목 목록 길이·순서가 같고, 셔플·증강 난수를 학습 시드에서 별도 Generator로 파생하면 같음. **null test(§7.2)로 확인** |

### 3.3 생성·노출

| Q | 질문 | 권고 답 |
|---|---|---|
| Q11 | ×k에서 생성본을 원본마다 몇 장 만드나? | **원본당 정확히 k−1장**. 최대 배수(×20)용 19장을 한 번에 만들고, 작은 k는 생성 번호 1…k−1만 사용 → 생성본도 ×2⊂×4⊂×10⊂×20 포함 관계 |
| Q12 | 검수에서 탈락한 생성본은 어떻게 채우나? | 같은 부모에서 다음 생성 시드로 대체하고 `replaced_from`을 기록. 대체 후에도 원본당 개수는 k−1로 유지(노출 계획이 B와 어긋나지 않게) |
| Q13 | 병리학적 라벨 보존을 누가 판정하나? | **[결정 필요]** 병리 전문가 접근이 없다면, (1) 무결성·중복 자동 검사, (2) 팀원 2명 독립 육안 검수(블라인드, 원본/생성 섞어 제시), (3) 기준 분류기 일치율을 **각각 따로** 보고하고 "전문가 검수 아님"을 명시 |
| Q14 | Mixup은 클래스 간인가, TUM끼리인가? | 주 비교 D는 **클래스 간 Mixup(soft label, α=0.2)**, 동일 클래스 Mixup은 `mixup_intra` 변형. D도 B×k와 같은 항목 목록 위에서 실행해 노출을 맞춤 |
| Q15 | 철민 96.59/87.00 vs 현아 96.41/약 89 차이는? | 원인 확정 불가. §7.1의 "공통 시드 1개 정렬 실험"으로 데이터·초기화·head·update 수를 하나씩 맞춰 차이가 어디서 사라지는지 기록 |

### 3.4 판정·일정

| Q | 질문 | 권고 답 |
|---|---|---|
| Q16 | "1,000장에 근접" 허용 차이(TUM Recall 3%p, TUM F1 2%p, Macro-F1 1%p, 비TUM Macro-F1 1%p)를 채택하나? | 채택하되 **평균 차이와 쌍 차이 95% CI 하한** 둘 다 기준 안일 때만 "근접"이라 표현 |
| Q17 | 다중 비교(×2/×4/×10/×20, 여러 기법)를 어떻게 처리하나? | k*와 결합 기법은 **val_select로 먼저 하나만 고르고**, test에서는 사전에 정한 비교 4개(A vs ref, B* vs A, C* vs B*, 최종 vs ref)만 확증 검정. 나머지는 탐색 결과로 표시 |
| Q18 | 10/30까지 무엇이 "완료"인가? | §8의 체크리스트(데이터 manifest가 GitHub에 올라가고 `tools/check_data_v2.py` 통과) |


#### Q2 답: 부분집합 TUM 겹침 (10/29, 커밋된 `tum_order.json`으로 계산)
`data_manifests/pm224_v2_p11/subsets/*/tum_order.json`의 `tum_source_indices` 앞 n장 기준, 두 부분집합이 공유하는 TUM 장수다. 서버의 실제 이미지 폴더로 확인한 값은 아니다.

TUM 50장 (무작위 기대값 50×50/1000 = 2.5장)

| | r011 | r101 | r102 | r103 | r104 | r105 |
|---|---|---|---|---|---|---|
| r011 | 50 | 4 | 2 | 4 | 5 | 2 |
| r101 | 4 | 50 | 3 | 2 | 0 | 3 |
| r102 | 2 | 3 | 50 | 2 | 3 | 1 |
| r103 | 4 | 2 | 2 | 50 | 2 | 2 |
| r104 | 5 | 0 | 3 | 2 | 50 | 2 |
| r105 | 2 | 3 | 1 | 2 | 2 | 50 |

TUM 200장 (기대값 200×200/1000 = 40장)

| | r011 | r101 | r102 | r103 | r104 | r105 |
|---|---|---|---|---|---|---|
| r011 | 200 | 40 | 35 | 44 | 46 | 40 |
| r101 | 40 | 200 | 39 | 47 | 38 | 47 |
| r102 | 35 | 39 | 200 | 30 | 46 | 34 |
| r103 | 44 | 47 | 30 | 200 | 40 | 31 |
| r104 | 46 | 38 | 46 | 40 | 200 | 42 |
| r105 | 40 | 47 | 34 | 31 | 42 | 200 |

50장 겹침은 0~5장, 200장 겹침은 30~47장으로 둘 다 무작위 기대값 근처다. 겹침 수가 같은 사진을 쓰지 않는다는 뜻일 뿐, 결과가 통계적으로 독립이라는 뜻은 아니다.
---

## 4. 데이터 v2 설계

### 4.0 기존 전달본 `pathmnist224_TUM_seed11`의 재현성 (2026-10-29 점검)

**결론: 재현 가능합니다.** 다만 "재현"을 두 수준으로 나눠야 합니다.

| 수준 | 방법 | 상태 |
|---|---|---|
| (a) 같은 파일 받기 | tar 7개 + `SHA256SUMS.txt`, `sha256sum -c` | **[확인]** 전달본 7개 모두 OK |
| (b) 같은 선택의 근거 | `selection_indices.json`과 manifest의 원본 인덱스·순위·픽셀 해시 | **[확인]** 아래 내부 일관성 검사 통과 |
| (c) 공식 NPZ에서 다시 만들기 | `rebuild_from_official_npz.py --seed 11` (NPZ MD5 `2c51a510…` 확인 후 `SeedSequence([11, class_id])` 순열의 앞 1,000장) | **미실행.** 공식 NPZ와 numpy가 필요. 계산 노드에서 실행 후 결과의 `selection_indices.json`과 비교 |
| (d) PNG 픽셀이 원본과 같은지 | `verify_dataset.py` (PNG를 디코딩해 manifest의 해시와 비교) | **미실행.** 서버에서 해제 후 실행 |

내부 일관성 검사 결과 (manifest·`selection_indices.json`만 사용, 이미지는 풀지 않음):

- 9개 클래스 모두 1,000개, 중복 없음. `train_pool.csv`의 이미지 = `selection_indices.json`의 이미지, `selection_rank`도 순서와 일치
- `tum_0050/0100/0200/0500`의 TUM = TUM 순서의 앞 n장, 50⊂100⊂200⊂500⊂1,000 성립
- 모든 조건에서 비TUM 8,000장의 (인덱스, 픽셀 해시)가 완전히 같음
- val 10,004 / test 7,180이 공식 클래스 수와 같고, 전체 26,184장의 픽셀 해시가 모두 서로 다름(분할 간 픽셀 중복 없음)

주의할 점:

1. **(c)는 numpy 버전에 의존할 수 있습니다.** 제작 시 numpy 2.3.5였습니다. numpy는 `Generator`의 난수열이 버전 간에 같다고 보장하지 않으므로, 재생성 결과가 다르면 **`selection_indices.json`을 정답으로** 삼습니다.
2. **저장소 도구로는 재현되지 않습니다(D5).** `prepare_pathmnist_splits.py --pool-seed 11 --subset-seed 11`은 다른 난수 규칙을 써서 다른 이미지를 뽑습니다.
3. **팀원 서버의 사본이 이 전달본과 같은지는 따로 확인해야 합니다.** 보민의 `prep_data.sh`가 같은 파일명(`pathmnist224_TUM_seed11_part*.tar`, `SHA256SUMS.txt`)을 쓰므로 같은 전달본일 가능성이 높습니다. 각자 `SHA256SUMS.txt`의 7줄이 이 전달본과 같은지 대조합니다.
4. `tum_0010`은 전달본에 없지만, `selection_indices.json["8"]`의 앞 10장이며 이미 풀에 있으므로 **새 이미지 없이 만들 수 있습니다.**
5. 조건 폴더는 hardlink가 아니라 **상대 심볼릭 링크**입니다. Linux tar로 풀어야 하고, `pool/`과 `conditions/`를 따로 옮기면 깨집니다.

따라서 v2는 **이 전달본을 풀로 채택**합니다. 기존 TUM 순서는 `r011`이 되고 기존 결과와 데이터가 이어집니다. 새 부분집합 r101–r105는 같은 TUM 1,000장의 순서만 바꿉니다.

### 4.1 이름과 식별자

| 식별자 | 값 | 의미 |
|---|---|---|
| `data_version` | `pm224_v2_p11` | 기존 전달본 `pathmnist224_TUM_seed11`의 풀(공식 NPZ MD5 `2c51a510…`, `SeedSequence([11, c])`) |
| `subset_id` | `r011`, `r101` … `r105` | `r011` = 기존 TUM 순서(`selection_indices.json["8"]`), `r101`–`r105` = 같은 TUM 1,000장을 `SeedSequence([seed, 8])`의 PCG64 순열로 재정렬. 생성한 순서는 `tum_order.json`으로 커밋하고, 이후에는 이 파일이 정답 |
| `cond` | `tum_0010` … `tum_0500`, `balanced_1000` | 기존 이름 규칙 그대로 |
| `exposure` | `x01`, `x02`, `x04`, `x10`, `x20` | TUM 항목 수 = k·n |
| `source` | `orig`, `gen`, `mix` | 슬롯을 채우는 방식(B=orig, C=gen, D=mix) |
| `gen_version` | 예: `dmix_v1` | 생성 설정 묶음(모델·프롬프트·파라미터) |
| `protocol_id` | `P2` | §5의 학습 설정 묶음 |

### 4.2 GitHub에 올리는 것 (작은 텍스트 파일만)

```
data_manifests/pm224_v2_p11/
  legacy/                       # 전달본의 기록 파일을 그대로 복사 (수정 금지)
    dataset_config.json  selection_indices.json  validation_report.json
    SHA256SUMS.txt  rebuild_from_official_npz.py  verify_dataset.py
    manifests/train_pool.csv  val_pool.csv  test_pool.csv   # path, source_index, selection_rank, pixel_sha256
  metadata.json                 # data_version, legacy tar SHA256 목록, subset 시드, 생성 도구 git commit
  val_roles.json                # val source_index → val_select / val_cal / val_feedback (클래스별 층화, seed 7)
  source_map.csv                # split,source_index,source_filename (Q4 확인 후, 없으면 생략)
  subsets/
    r011/                       # 기존 TUM 순서 (selection_indices["8"] 그대로)
      tum_order.json            # TUM 1,000장 순서 (앞 n장 = tum_n 조건)
      conditions/tum_0010.csv … tum_0500.csv, balanced_1000.csv   # 전달본 manifest와 같은 열
    r101/ … r105/               # 같은 TUM 1,000장의 새 순서
  overlap_report.csv            # 부분집합 쌍별 TUM 공유 장수 (Q2)
generated_manifests/<gen_version>/<subset_id>/generated.csv   # §4.5 (이미지는 서버에만)
plans/<subset_id>/<cond>_<exposure>.csv                       # §5.3 항목 목록 (B/C/D 공용)
```

- 용량: 전달본 manifest CSV가 각각 약 1MB입니다(풀 3개 약 3.4MB). 조건별 CSV는 subset마다 6개라 합쳐서 수십 MB가 될 수 있으므로, **조건 CSV는 `tum_order.json` + 풀 CSV에서 다시 만들 수 있는 파생물로 보고 커밋하지 않는 안**도 검토합니다(**[결정 필요]**).
- `data/`는 `.gitignore`에 걸리므로 **`data_manifests/`** 이름을 씁니다(D11).
- 비TUM 8개 클래스는 모든 subset에서 같은 1,000장이며, 로더가 (class, source_index)로 정렬해 순서까지 같게 만듭니다(D6 해결).

### 4.3 서버에 두는 것 (Seraph, 이미지 파일)

`AGENTS.md` 규칙(큰 파일은 `/data/<계정>/`, 학습은 노드 로컬, master 노드에서 해제·검색 금지)과 보민의 `prep_data.sh` 방식을 그대로 따릅니다.

```
# 보관용 (NAS)
/data/$USER/pathmnist_tar/                 # 기존 그대로 (보민 prep_data.sh 경로)
  pathmnist224_TUM_seed11_part01…07.tar    # 풀 = 전달본 그대로, 새로 만들지 않음
  SHA256SUMS.txt
/data/$USER/pathmnist_v2/
  src/pathmnist_224.npz                    # 선택: 재생성 검증(§4.0 (c))용 공식 원본
  tar/pm224_v2_gen_<gen_version>.tar       # 생성 이미지
  tar/SHA256SUMS_gen.txt
  torch_home/                              # ImageNet ResNet-18 가중치 (Q8)

# 학습용 (GPU 노드 로컬, job 시작 시 복사·검증·해제)
/local_datasets/$USER/pathmnist224_TUM_seed11/      # 전달본 해제 결과 그대로 (= r011)
  pool/{train,val,test}/<00_ADI…08_TUM>/<split>_<source_index:06d>.png
  conditions/{balanced_1000,tum_0500,…,tum_0050}/   # 전달본의 상대 심볼릭 링크
  manifests/  selection_indices.json  verify_dataset.py
/local_datasets/$USER/pm224_v2/
  .ready
  subsets/<r011|r101…r105>/conditions/<cond>/{train,val,test}/<class>/   # 기존 로더용 상대 심볼릭 링크 (tum_0010 포함)
  generated/<gen_version>/<subset_id>/<parent_index:06d>_g<j:02d>.png
  cache/<subset_id>/                       # 현아 로더 npy 캐시 (아래 주의)
```

- 풀은 **전달본 1벌**만 둡니다. subset은 manifest와 링크 폴더만 다릅니다(D7 해결).
- `subsets/*/conditions/` 링크 폴더는 전달본과 같은 방식(상대 심볼릭 링크)으로 `tools/build_data_v2.py --link-root`가 GPU 노드에서 만듭니다. 링크는 작은 파일이라 tar로 옮기지 않고 노드마다 다시 만들어도 됩니다. `tools/check_data_v2.py`가 모든 링크가 풀 안을 가리키고 조건별 개수가 맞는지 확인합니다.
- 생성 이미지는 원본 경로에 절대 쓰지 않습니다. 풀과 생성 폴더는 해제 후 `chmod -R a-w`.
- 현아 코드의 캐시는 `PATHMNIST_CACHE=/local_datasets/$USER/pm224_v2/cache/<subset_id>`처럼 **데이터 버전과 subset을 경로에 포함**합니다(같은 cond 이름이 subset마다 다른 이미지).

**[결정 필요]** 팀원끼리 `/data/<계정>`을 서로 읽을 수 있는지 확인이 필요합니다. 읽을 수 없다면 현아가 만든 tar와 `SHA256SUMS.txt`를 각자 자기 `/data/$USER/pathmnist_v2/tar/`로 복사하고, 해제 후 `check_data_v2.py`로 GitHub manifest와 대조합니다(누가 만들든 manifest와 픽셀 해시가 같으면 같은 데이터).

### 4.4 원본 목록(manifest) 필드

조건 파일(`subsets/r101/conditions/tum_0050.json`)은 기존 도구 형식(`condition`, `class_counts`, `train_indices_by_class`)을 유지하고, 사람이 보기 위한 CSV를 함께 냅니다.

| 필드 | 예 | 비고 |
|---|---|---|
| `dataset_version` | `pm224_v2_p11` | |
| `source_sha256` | (NPZ 해시) | metadata와 같아야 함 |
| `official_split` | `train` | |
| `source_index` | `48213` | split 안의 행 번호 (전달본 열 이름과 같게) |
| `source_filename` | Q4 결과 | 매핑 미확인 시 빈칸 |
| `class_id`, `class_name` | `8`, `TUM` | |
| `subset_id`, `condition`, `rank` | `r101`, `tum_0050`, `17` | rank = TUM 순서에서의 위치(포함 관계 검증용) |
| `relative_path` | `pool/train/08_TUM/train_048213.png` | |
| `pixel_sha256` | | 디코딩한 RGB 바이트 해시 |

### 4.5 생성본 manifest (`generated.csv`)

| 필드 | 설명 |
|---|---|
| `generated_id` | `<subset_id>_<parent_index>_g<j>` |
| `parent_original_ids` | 부모 source_index (Mixup류는 `a;b`) |
| `slot_j` | 1…19 (Q11, 작은 k는 j ≤ k−1만 사용) |
| `gen_version`, `model_name`, `model_sha256` | |
| `prompt`, `gen_seed`, `params_json` | |
| `mix_lambda` | 혼합 계수(해당 시) |
| `qc_auto` | 무결성·중복·크기 검사 결과 |
| `qc_human_a`, `qc_human_b` | 검수자 2명 독립 판정 (Q13) |
| `qc_model_agree` | 기준 분류기의 TUM 예측 여부(라벨 보존의 근거로 단독 사용 금지) |
| `status`, `replaced_from` | `accepted` / `rejected`, 대체 이력 |
| `relative_path`, `pixel_sha256` | |

**허용 범위 규칙**: `parent_original_ids`는 반드시 해당 `subset_id`의 해당 `cond` TUM 목록 안이어야 합니다. 예: `r101/tum_0050`용 생성본의 부모는 `tum_order.json[r101][:50]` 안에서만. `check_data_v2.py`가 위반 시 실패시킵니다.

> "50 → 1,000 → 50" 실험은 이름을 분리합니다: `C×20`(원본 50 + 생성 950), `B×20`(원본 50 × 20회), `select50_from_C×20`(선택 실험, 최종 50개의 고유 부모 수를 함께 보고).

---

## 5. 학습 프로토콜 P2

### 5.1 고정값 (`configs/protocol_p2.json`에 그대로 기록)

| 항목 | P2 값 | 현재 코드와의 차이 |
|---|---|---|
| 모델 | `ResNet18_Weights.IMAGENET1K_V1` + `nn.Linear(512, 9, bias=True)`, 전체 미세조정 | 현아와 같음. 보민 기본(scratch, cosine)과 다름 |
| 입력·정규화 | RGB 224, crop 없음, ImageNet mean/std | 같음 |
| 기본 증강 | hflip 0.5, vflip 0.5, rot90 k∈{0,1,2,3} 균등 | 현아 `flip_rot`, 보민 `--rot90`과 같음 |
| optimizer | AdamW, lr 3e-4, wd 1e-4, betas (0.9, 0.999), 단일 lr | 보민의 backbone/head 분리 lr 미사용 |
| batch | 64, drop_last | |
| 정밀도 | fp16 autocast + GradScaler, 손실은 `logits.float()` | 보민 기본 bf16 |
| 학습량 | **4,200 update 고정** (조건·노출과 무관) | 현재 epoch 기준(D1) |
| scheduler | 200 update 선형 warmup → cosine 0 | 현아 `lr_factor`와 같음 |
| 검증 | 140 update마다(30회), `val_select`에서 | 현재 val 전체 |
| 체크포인트 | best(`val_select` Macro-F1 최고, 동점이면 먼저)와 last(4,200 update 직후) 둘 다 저장. **주 분석은 raw last@4200** (변경 이력 1번) | `>`비교라 이미 "먼저" 규칙 |
| 저장 | best + last의 val/test logit, test 특징(512) | `save_run`에 last도 extra로 |
| 난수 | `seed` → (init, shuffle, aug, mixup) 각각 별도 `torch.Generator`(seed·1000+i) | 현아는 shuffle/aug 분리됨, 보민은 전역 |

LDAM 계열을 위한 보조 프로토콜 `P2-cos`: P2와 동일하되 head만 `NormedLinear`(s=30). CE·CE+DRW·LDAM-DRW·ARCE를 이 프로토콜에서 같이 돌립니다(Q7).

### 5.2 손실·단계 설정

| 방법 | 정의 | 고정 하이퍼파라미터 |
|---|---|---|
| `ce` | 표준 CE | — |
| `wce` | \(w_c=N/(Cn_c)\), \(n_c\)=**고유 원본 수**, 배치 손실은 가중치 합으로 정규화 | p=1 (`variant=p1`) |
| `cb` | effective number, \(w_c = C\tilde w_c/\sum_j \tilde w_j\) | β=0.999 (`b0.999`) |
| `ce_drw` | update 0–3,359은 CE, 3,360–4,199은 CB 가중치 | β=0.999, 전환 80% |
| `ldam_drw` | LDAM margin + 위와 같은 DRW | max_m 0.5, s 30, β 0.999, 전환 80% |
| `arce` | 보민 구현, 피드백은 **`val_feedback`만**. 식은 보민이 원문 식 13·14와 정정문으로 대조(10/29), 원문과 다른 점은 F1 하한 0.01뿐 (`formula_verified=true`) | 보민 기본값, `arce_mode=full` |
| `ce_la` (A-보정) | A 모델의 logit에 \(\tau\log\pi\) 보정 또는 TUM 상수 b, **`val_cal`에서만 적합** | τ 또는 b 하나 |
| `ce_ts` | temperature scaling, `val_cal`에서 적합 | 확률 지표용, 판정 경계와 구분 |

### 5.3 노출 계획(항목 목록) — B/C/D를 짝짓는 장치

`tools/build_exposure_plan.py`가 `plans/<subset>/<cond>_<exposure>.csv`를 만듭니다.

```
item_id, class_id, parent_index, slot_j
0      , 0       , 12          , 0        # 비TUM 8,000행: slot_j=0 (원본)
...
8000   , 8       , 48213       , 0        # TUM: 원본마다 k행, slot_j = 0..k-1
8001   , 8       , 48213       , 1
...
```

- 학습기는 이 목록을 셔플(학습 시드의 shuffle Generator)해 4,200 update 동안 순환합니다.
- 슬롯을 채우는 방법만 다릅니다: **B**: 모든 slot → 원본 이미지 / **C**: slot 0 → 원본, slot j≥1 → 생성본 `g<j>` / **D**: B와 같은 목록 + 배치 단위 Mixup.
- 따라서 같은 학습 시드에서 B와 C는 **같은 update에 같은 부모의 같은 슬롯**을 봅니다. C−B 차이는 "슬롯 내용"에서만 생깁니다.
- `x01`의 B는 정의상 A와 같은 목록입니다(§7.2 null test).
- 학습 로그에 원본별 실제 노출 횟수(`exposure_log.csv`: parent_index, n_seen, mixup 기여량 Σλ)를 남깁니다.
- WCE와 오버샘플링을 결합하는 실험은 `wce_basis=unique`(고유 원본 기준) / `wce_basis=items`(항목 수 기준)를 `variant`로 구분합니다.

---

## 6. 팀 역할 분담과 상호 검증

### 6.1 트랙

| 트랙 | 담당 | 범위 | 핵심 산출물 |
|---|---|---|---|
| T1 데이터·손실 기준선 | **현아** | 데이터 v2 생성·manifest·val 분할, A / A-WCE / A-CB / A-보정 / 1,000 참조선, 부분집합 검증(H3) | `data_manifests/`, `tools/build_data_v2.py`, `tools/check_data_v2.py`, A 계열 결과 |
| T2 학습기·노출·증강 | **철민** | 공통 학습기 v2(P2), 노출 계획, B×k, 생성 증강 C×k, Mixup D×k, 생성본 QC | `code/v2/`, `tools/build_exposure_plan.py`, `generated_manifests/`, B/C/D 결과 |
| T3 평가·단계 학습·판정 | **보민** | 평가 지표 v2, `save_run` 스키마 2, CE+DRW / LDAM-DRW / ARCE(P2, P2-cos), 통계 판정 스크립트, 결합 실험(H5) | `code/v2/metrics.py`, `tools/stats_v2.py`, 판정 보고서 |

### 6.2 검증 순환 (A → B → C → A)

각 산출물은 만든 사람이 아닌 사람이 아래 절차로 확인하고 PR에 결과를 붙입니다.

| 산출물 | 만든 사람 | 검증자 | 검증 절차(합격 조건) |
|---|---|---|---|
| 데이터 v2 manifest | 현아 | 철민 | 자기 서버 사본의 `SHA256SUMS.txt` 대조 + `verify_dataset.py` 통과, 자기 계정에서 `build_data_v2.py`를 독립 실행해 `tum_order.json`·`val_roles.json`의 sha256이 GitHub 것과 동일, `check_data_v2.py` 통과 |
| 학습기 v2 | 철민 | 보민 | null test 3종(§7.2) 통과 + 같은 시드 2회 실행의 logit 차이 기록(cuDNN 비결정성 범위 문서화) |
| 노출 계획·생성본 | 철민 | 현아 | 부모가 허용 범위 안, 원본당 k−1개, B/C 목록의 `(parent, slot)` 열이 완전히 같음 |
| 평가 v2·save_run 2 | 보민 | 현아 | 기존 run 3개의 logit으로 재계산 시 기존 지표와 일치(1e-6), 새 지표는 sklearn과 교차 확인 |
| 통계 판정 | 보민 | 철민 | 합성 데이터(차이 0 / 차이 있음)에서 판정 스크립트가 각각 "차이 없음 / 있음"을 내는지 |
| 각 트랙의 결과 run | 각자 | 다른 1명 | 무작위로 1개 run을 골라 같은 config로 재실행, TUM F1 차이 기록 |

### 6.3 트랙별 사전 등록 비교

| 트랙 | 비교(시드 쌍) | 판정 |
|---|---|---|
| T1 | A-WCE − A, A-CB − A, A-보정 − A | TUM F1 쌍 차이 95% CI, 비TUM Macro-F1 하락 1%p 이내 |
| T2 | B×k − A, **C×k − B×k**, C×k − D×k | 주 가설 H2: C×k* − B×k*의 TUM F1 쌍 차이 CI 하한 > 0 |
| T3 | CE+DRW − A, LDAM-DRW − CE+DRW(P2-cos), 결합 − C×k* | margin의 추가 효과는 같은 head·전환 시점끼리만 |

---

## 7. 검증 논리

### 7.1 정렬 실험 (11/3까지, 학습 시드 11 하나)

기존 결과 차이(Q15)와 v2 이전의 차이를 한 줄씩 줄여 가며 기록합니다.

| 단계 | 변경 | 기대 |
|---|---|---|
| S0 | 현아 기존 코드, 기존 데이터, tum_0050, epoch 30 (3,750 update) | 기존 CSV 재현 |
| S1 | 데이터만 v2 r101로 | 데이터 차이 크기 |
| S2 | update 4,200 고정 | 학습량 차이 크기 |
| S3 | 학습기 v2(P2)로 교체 | S2와 같은 수준이어야 함(아니면 학습기 버그) |

### 7.2 Null test (학습기 v2 합격 조건)

1. **B×1 ≡ A**: 같은 시드에서 항목 목록·배치 순서가 같아야 하며 best_step과 test logit이 결정적 연산 범위 안에서 일치.
2. **C(생성본=원본 복사) ≡ B**: 생성 폴더에 원본을 그대로 복사해 넣고 C를 돌리면 B와 같아야 함 → 슬롯 매핑 버그 검출.
3. **누수 검사**: 학습 중 읽은 모든 파일의 (split, source_index)를 로그로 남기고, 해당 cond의 허용 목록 밖 TUM이 0개인지 확인. val/test 파일의 pixel hash가 train과 겹치지 않는지 확인.

### 7.3 통계 판정

- **(구현 기준, 변경 이력 5번)** 비교는 `configs/comparisons_v2.json`의 J1–J4만 확정 가족이다. 각 쌍은 seed가 같고, 명세의
  `pair_fields` 가운데 `allowed_differences` 밖의 값(데이터·평가 ID·프로토콜·checkpoint·후처리 등)이 모두 같아야 한다.
  주 p-value는 단측 paired t(우월성 μΔ>0, 비열등성 μΔ>−δ), CI는 차이 벡터의 쌍 index 재표본 부트스트랩(10,000회, 고정 seed),
  '네 지표 모두 근접'은 지표별 p의 최댓값(IUT), J1–J4 주장 p에 Holm. 근접 통과 = Holm p<.05 + 네 지표 평균 Δ>−δ + 각 CI 하한>−δ
  (보수적 추가 조건이며 부트스트랩 CI는 Holm 동시 구간이 아님). 아래 원 제안 문장은 참고로 남긴다.
- **쌍 단위**: 같은 `subset_id`·학습 시드 끼리 차이 \(d_s\)를 계산. 10개 시드의 평균과 **부트스트랩 95% CI(10,000회)**, 보조로 Wilcoxon 부호순위.
- **이미지 단위**: 시드별 test 예측으로 McNemar(TUM 클래스 이미지 한정)를 보조로 보고.
- **부분집합 일반화(H3)**: r101–r105 × 시드 3개(11/22/33). 부분집합별 C−B 평균의 부호가 5개 중 몇 개에서 같은지와, 부분집합을 무작위 효과로 둔 평균 차이를 함께 보고. "고정 부분집합 10시드"와 "부분집합 5×3시드"를 **별도 표**로.
- **다중 비교**: Q17대로 확증 비교 4개만 Holm 보정. k*·결합 기법 선택은 val_select 결과로만.
- **1,000 참조선**: subset과 무관하게 이미지가 같으므로 시드 10개 1벌만 학습하고 복제 집계하지 않음.

### 7.4 지표 (평가 v2)

| 역할 | 지표 |
|---|---|
| 체크포인트 선택 | val_select Macro-F1 |
| 주 효과 | TUM F1, TUM Recall |
| 오탐 | TUM Precision, 비TUM→TUM 오분류 수 |
| 다른 클래스 | 비TUM Macro-F1, 클래스별 Recall, NORM↔TUM 혼동 |
| 전체 | Macro-F1, balanced accuracy |
| 순위 | TUM AP |
| 확률 | NLL, Brier, ECE(15 bin), 보정 전/후 (`val_cal`에서 적합한 T) |
| 안정성 | best vs last 차이, 시드·부분집합 분산 |

---

## 8. 저장소 변경 계획 (파일별)

> **구현 후 주석.** 실제로 추가·수정한 파일 목록과 CLI는 `docs/VALIDATION_V2.md` §1과 `docs/RUNBOOK_V2.md`가 기준이다.
> 아래 표의 PR 단위·담당은 원 제안이며, 일부 파일 이름·인자는 구현에서 바뀌었다
> (예: `code/v2/train.py`는 plan을 `--exposure`로 직접 만들고 `--plan` 파일을 받지 않음, 생성본 binding은 `--gen-binding`).

공통 코드 변경이므로 `AGENTS.md` §5에 따라 **브랜치 → PR → 다른 팀원 1명 확인 후 병합**합니다. 기존 파일은 가능한 한 수정하지 않고 옆에 추가합니다.

### 8.1 추가·수정 목록

| 경로 | 신규/수정 | 담당 | PR | 내용 |
|---|---|---|---|---|
| `docs/BASELINE_V2.md` | 신규 | 전원 | PR0 | 이 문서 |
| `docs/DATA_V2.md` | 신규 | 현아 | PR1 | 서버에서 데이터 v2 만들기·복사·검증 절차(명령어 포함) |
| `configs/data_pm224_v2.json` | 신규 | 현아 | PR1 | data_version, NPZ sha256, pool_seed, subset_seeds, val_roles seed·비율 |
| `configs/protocol_p2.json`, `configs/protocol_p2_cos.json` | 신규 | 철민 | PR2 | §5.1 고정값, ImageNet 가중치 sha256 |
| `tools/build_data_v2.py` | 신규 | 현아 | PR1 | 전달본의 `selection_indices.json`·풀 CSV를 읽어 r011(기존 순서)과 r101–r105 `tum_order.json`, 조건 CSV(tum_0010 포함), `val_roles.json`, `overlap_report.csv` 생성. `--link-root`를 주면 노드 로컬에 기존 로더용 상대 심볼릭 링크 폴더 생성. 이미지는 새로 만들지 않음 |
| `tools/check_data_v2.py` | 신규 | 현아 | PR1 | sha256, 포함 관계, 클래스 수, 비TUM 동일성, val/test 고정, 생성본 부모 허용 범위, 링크가 풀 안을 가리키는지, 누수 |
| `data_manifests/pm224_v2_p11/**` | 신규 | 현아 | PR1 | §4.2 (전달본 기록 파일 복사 + `build_data_v2.py` 출력) |
| `tools/build_exposure_plan.py` | 신규 | 철민 | PR2 | §5.3 항목 목록 생성 |
| `plans/r10x/*.csv` | 신규 | 철민 | PR2 | 노출 계획 |
| `code/v2/data.py` | 신규 | 철민 | PR2 | manifest + plan + generated를 읽는 Dataset, uint8 GPU 상주(보민 방식)·npy 캐시(현아 방식) 선택 |
| `code/v2/train.py` | 신규 | 철민 | PR2 | P2 학습기 단일 진입점(아래 예시) |
| `code/v2/losses.py` | 신규 | 보민(+현아) | PR3 | ce/wce/cb/ce_drw/ldam_drw/arce. 기존 `code/hyeona/losses.py`, `code/bomin/pathmnist/losses/`를 import 또는 이식(수식 변경 없이) |
| `code/v2/augment.py` | 신규 | 철민 | PR2 | flip_rot, Mixup(soft label, 기여량 로그) |
| `code/v2/metrics.py` | 신규 | 보민 | PR3 | §7.4 지표 |
| `code/v2/calibrate.py` | 신규 | 현아 | PR3 | val_cal에서 temperature·logit 보정 적합 |
| `code/save_run.py` | **수정** | 보민 | PR3 | `schema=2`: 선택 인자 `data=dict(data_version, subset_id, exposure, source, gen_version)`, `protocol_id`. 값이 있으면 `run_id`에 `_r101_x04_gen` 등 접미사. 인자 없으면 기존 동작 그대로(하위 호환) |
| `tools/collect.py` | **수정** | 보민 | PR3 | `REFERENCE`에 `pretrained=True, head="linear", total_updates=4200` 추가, 비교 키에 `data_version/subset_id/protocol_id` 포함, schema 1은 `legacy` 표시 |
| `tools/validate.py` | **수정** | 보민 | PR3 | schema 2 필수 필드 검사 |
| `tools/stats_v2.py` | 신규 | 보민 | PR4 | 쌍 차이·부트스트랩 CI·Wilcoxon·McNemar·Holm, 결과를 `results/analysis/*.json`으로 |
| `scripts/seraph/prep_data_v2.sh` | 신규 | 현아 | PR1 | 보민 `prep_data.sh`를 일반화(데이터 버전 인자, 락, sha256 확인, `.ready`) |
| `scripts/seraph/run_v2.sbatch` | 신규 | 철민 | PR2 | 학습 job 템플릿(GPU 노드에서 prep → train → save_run) |
| `tests/test_data_v2.py` | 신규 | 현아 | PR1 | 합성 NPZ로 subset 5계열 포함 관계·정렬·val_roles 층화 |
| `tests/test_exposure_plan.py` | 신규 | 철민 | PR2 | B/C 목록 일치, 원본당 k행, x01=A |
| `tests/test_metrics_v2.py` | 신규 | 보민 | PR3 | 지표 정의, schema 1 재계산 일치 |
| `.github/workflows/validate.yml` | **수정** | 보민 | PR3 | `pip install numpy pillow scikit-learn` 후 `python -m unittest discover -s tests` 추가(D10) |
| `.gitignore` | **수정** | 현아 | PR1 | `generated/`, `cache/`, `*.png` 추가(서버 이미지가 섞여 올라가지 않게). `data_manifests/`는 제외하지 않음 |
| `AGENTS.md`, `README.md` | **수정** | 전원 | PR4 | 새 method 이름(`ce_drw`, `ce_la`, `oversample`, `genaug`, `mixup`)과 `exposure`·`subset_id` 규칙 반영. **AGENTS.md §2에 따라 새 이름은 팀 합의 후 추가** |
| `results/status.json` | 수정 | 각자 | 수시 | v2 진행 상황 |

결과 경로는 기존과 같습니다: `results/<owner>/<method>/<run_id>/run.json`. 예: `results/cheolmin/genaug/genaug_tum_0050_s11_r101_x04_dmix_v1/run.json`.

### 8.2 학습기 사용 예 (제안 인터페이스)

```bash
# GPU 노드 job 안에서만 실행 (master 금지)
bash scripts/seraph/prep_data_v2.sh pm224_v2_p11 dmix_v1
export PATHMNIST_V2_ROOT=/local_datasets/$USER/pm224_v2_p11
export TORCH_HOME=/data/$USER/pathmnist_v2/torch_home
python code/v2/train.py --protocol configs/protocol_p2.json \
  --data configs/data_pm224_v2.json --subset r101 --cond tum_0050 \
  --plan plans/r101/tum_0050_x04.csv --source gen --gen-version dmix_v1 \
  --method ce --seed 11 --owner cheolmin --out results
```

```python
# code/v2/data.py 의 공개 함수(제안)
ds_train = PlanDataset(root, manifests="data_manifests/pm224_v2_p11", subset="r101",
                       cond="tum_0050", plan="plans/r101/tum_0050_x04.csv",
                       source="gen", gen_version="dmix_v1")
ds_val_select = EvalDataset(root, manifests=..., split="val", role="val_select")
ds_test = EvalDataset(root, manifests=..., split="test")
```

### 8.3 기존 로더를 그대로 쓰고 싶을 때

- 현아: `PATHMNIST_ROOT=/local_datasets/$USER/pm224_v2/subsets/r101`, `PATHMNIST_CACHE=/local_datasets/$USER/pm224_v2/cache/r101` (r011은 기존 `pathmnist224_TUM_seed11` 경로 그대로 써도 됨) (subset마다 캐시 분리 필수)
- 보민: `--data_root /local_datasets/$USER/pm224_v2/subsets/r101` (단, `CONDITIONS`에 `tum_0010` 추가 필요)
- 두 경우 모두 val은 공식 val 전체이므로 **val 역할 분할(§5.1)이 적용되지 않습니다.** v2 본 실험은 `code/v2/`로 돌리고, 기존 로더는 정렬 실험(§7.1)에만 씁니다.

---

## 9. 실행 규모

| 블록 | 구성 | 학습 run 수 |
|---|---|---|
| 참조선 | balanced_1000, CE, P2, 시드 10 | 10 |
| r101 주 비교 (tum_0050) | A, A-WCE, A-CB, CE+DRW, B×{2,4,10,20}, C×{2,4,10,20}, D×k* | 13 설정 × 시드 10 = 130 |
| P2-cos 대조 | CE, CE+DRW, LDAM-DRW, ARCE | 4 × 10 = 40 |
| 결합 | C×k* + 선택 기법 1–2개 | 최대 2 × 10 = 20 |
| 부분집합 검증 | r102–r105 × {A, B×k*, C×k*, 최종} × 시드 3 (r101은 기존 run 재사용) | 4 × 4 × 3 = 48 |
| tum_0010 | A, B×k*, C×k* (r101) × 시드 5 | 15 |
| 정렬 실험 | §7.1 | 4 |
| **합계** | | **약 267** |

A-보정·temperature scaling은 재학습이 없어 run 수에 넣지 않았습니다. 시드는 먼저 5개(11–55)로 k*와 결합 기법을 val_select로 고른 뒤 확증 비교 대상만 10개로 늘리므로 실제 수는 이보다 줄 수 있습니다. **run당 시간은 smoke run으로 측정해 이 표에 채웁니다**(현재 측정값 없음).

---

## 10. 일정

| 날짜 | 완료 조건 | 담당 |
|---|---|---|
| **10/30 (목)** | Q1–Q4, Q16–Q18 결정. 각자 서버 사본의 SHA256SUMS 대조·`verify_dataset.py` 실행, 전달본 기록 파일과 r011·r101–r105 manifest·val_roles가 PR1로 올라가고 철민이 독립 재생성으로 확인. 노드 로컬 링크 폴더 확인 | 현아(작성), 철민(검증) |
| 11/1 | Q3·Q13 생성 규칙 확정, 생성 시작. 노출 계획 PR2 초안 | 철민 |
| 11/3 | 학습기 v2 null test 통과, 정렬 실험 S0–S3 | 철민(작성), 보민(검증) |
| 11/5 | 평가 v2·save_run schema 2·CI 테스트 PR3 병합 | 보민(작성), 현아(검증) |
| **11/6** | 생성본 v1(`dmix_v1`) 이미지 tar + `generated.csv` + QC 결과 + 노출 계획 확정 | 철민(작성), 현아(검증) |
| **11/10 이전** | P2 동결(태그 `protocol-P2`). 이후 P2 변경은 새 protocol_id | 전원 |
| 11/10–11/17 | r101 5시드 → k*·결합 선택(val_select만) | 각 트랙 |
| 11/17–11/24 | 10시드 확장, 부분집합 검증, tum_0010 | 각 트랙 |
| 11/25 | `stats_v2.py` 판정 보고서, 철민 교차 확인 | 보민 |

---

## 11. 하지 않는 것

- test 결과로 k, 기법, 체크포인트, 보정값을 고르지 않습니다. 이미 test를 여러 번 본 사실은 보고서에 그대로 씁니다.
- 해당 조건 밖의 TUM 원본을 학습·생성·선택·참조 배치에 쓰지 않습니다.
- 1,000 참조선을 부분집합 수만큼 복제해 반복 수로 세지 않습니다.
- 생성본 품질을 기준 분류기 예측만으로 확정하지 않습니다.
- 결과 수치를 직접 계산해 넣지 않고 `save_run`에서만 계산합니다(`AGENTS.md` §3).
- Seraph 서버에서 AI 도구를 실행하지 않습니다(`AGENTS.md` §0).
