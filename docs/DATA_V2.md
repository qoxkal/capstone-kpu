# 데이터 v2 (`pm224_v2_p11`)

전달본 `pathmnist224_TUM_seed11`의 고정 풀을 그대로 쓰는 데이터 버전이다. **새 풀을 뽑지 않는다.**
`tools/prepare_pathmnist_splits.py`(공식 NPZ에서 새 풀을 뽑는 도구)와는 다른 경로이며, 둘은 서로를 대신하지 않는다.

## 1. 무엇이 정답인가 (canonical)

| 파일 (GitHub 추적) | 역할 |
|---|---|
| `data_manifests/pm224_v2_p11/legacy/selection_indices.json` | 클래스별 1,000장과 순서 (전달본 그대로) |
| `data_manifests/pm224_v2_p11/legacy/manifests/{train,val,test}_pool.csv` | 이미지 경로·원본 index·클래스·픽셀 SHA256 (전달본 그대로) |
| `data_manifests/pm224_v2_p11/subsets/<r>/tum_order.json` | 부분집합의 TUM 1,000장 순서. 앞 n장 = `tum_000n` 조건 |
| `data_manifests/pm224_v2_p11/val_roles.json` | 공식 val의 역할 분할 (val_select / val_cal / val_feedback) |
| `data_manifests/pm224_v2_p11/metadata.json` | 위 파일들의 SHA256, 풀 manifest 해시, 클래스 수, 검증 상태 |

그 밖의 `legacy/` 파일(`dataset_config.json`, `validation_report.json`, `SHA256SUMS.txt`, `rebuild_from_official_npz.py`,
`verify_dataset.py`, `README_ko.txt`)은 전달본의 증거로 복사한 것이며 고치지 않는다.

**파생물 (커밋하지 않음, 다시 만들 수 있음):** 조건별 학습 목록(코드가 manifest에서 계산), 노출 계획(`tools/build_exposure_plan.py`),
기존 로더용 링크 폴더(`tools/build_data_v2.py link`), 이미지 캐시. 학습에 실제로 쓴 목록의 해시는 run.json에 남는다
(`condition_manifest_hash`, `plan_hash`, `val_roles_hash`, `eval_manifest_hashes`).

## 2. 식별자

- `original_id = {data_version}:{official_split}:{source_index}` (예: `pm224_v2_p11:train:48213`). split과 index를 함께 써서
  train/val/test의 같은 번호를 섞지 않는다. 클래스는 검증용 필드다.
- `pixel_sha256`: 디코딩한 RGB uint8(C-contiguous) 바이트의 SHA256. 파일 바이트 해시와 다르다. 이미지 shape는 `[224,224,3]`.
- `source_filename`: 공식 매핑 자료를 확인하지 않아 `null`. 환자·슬라이드 ID도 없다 → `patient_independence_verified=false`.
  픽셀 중복이 없다는 것과 환자 독립성은 같은 뜻이 아니다.

## 3. 부분집합과 조건

| subset | 규칙 |
|---|---|
| `r011` | 전달본 TUM 순서 그대로 (`selection_indices.json["8"]`). 기존 결과와 같은 이미지 |
| `r101`–`r105` | TUM 1,000장의 source_index 오름차순에 NumPy `Generator(PCG64(SeedSequence([seed, 8])))`의 순열 |

- 조건: `tum_0010`, `tum_0050`, `tum_0100`, `tum_0200`, `tum_0500`, `balanced_1000`. 각 subset 안에서 10⊂50⊂100⊂200⊂500⊂1000.
- 비TUM 8,000장은 모든 subset·조건에서 같은 집합이며, 학습 목록은 `(class_id, source_index)`로 정렬한다. TUM 순서(rank)와 로더 순서는 별개다.
- `balanced_1000`은 과학적 조건 `pool1000`으로 기록한다. 링크 폴더를 subset마다 만들어도 결과는 공통 참조선 한 벌이다.
- subset 사이의 TUM 중복은 허용하며 `overlap_report.csv`에 조건별로 적는다 (실데이터 tum_0050: 쌍마다 0–5장).
- 커밋된 `tum_order.json`은 NumPy 2.3.5로 만들었다. NumPy 버전이 바뀌어 재계산 결과가 달라도 커밋된 파일이 정답이며 다시 쓰지 않는다.

## 4. 검증 수준 (서로 대신하지 않음)

| 수준 | 명령 | 의미 | 현재 상태 |
|---|---|---|---|
| logic | `python tools/check_data_v2.py --manifests data_manifests/pm224_v2_p11` | 파일 해시, 포함 관계, 비TUM 고정, val 역할, overlap 대칭 | 통과 (CI에서 매번) |
| tar | `... --tar-dir <tar 폴더>` | 7개 tar SHA256 + 내부 경로·링크가 전달본 폴더 안 | 한 PC에서 통과 (2026-10-29) |
| pixels | `... --pool-root <pathmnist224_TUM_seed11> --pixels` | PNG 26,184장 디코딩 픽셀 = manifest 해시 | 한 PC에서 통과 (2026-10-29) |
| npz | `... --npz pathmnist_224.npz` | 공식 원본과 픽셀·라벨 대조 (MD5 포함) | **미실행** (공식 NPZ 필요) |
| links | `... --link-root <links> --pool-root ...` | 링크가 pool 안을 가리키고 조건별 개수 일치 | 서버에서 링크를 만든 뒤 |
| generated | `... --gen-manifest ... --gen-binding ... --subset --cond --exposure` | 생성본 부모·slot·provenance | 생성본이 생긴 뒤 |

보고서는 `data_manifests/pm224_v2_p11/verification/`에 남긴다. **각 팀원의 서버 사본은 따로 확인해야 한다**
(`scripts/seraph/prep_data_v2.sh`가 tar·픽셀 검사를 하고 완료 서명을 남김).

## 5. 이미지·링크·캐시 (서버)

```
/data/$USER/pathmnist_tar/                    전달본 tar 7개 + SHA256SUMS.txt (보관용 NAS)
/local_datasets/$USER/pathmnist224_TUM_seed11/ 노드 로컬로 푼 전달본 (pool/, conditions/ 상대 symlink)
    .v2_ready.json                             prep_data_v2.sh 완료 서명 (SHA256SUMS + metadata.json 해시)
/local_datasets/$USER/pm224_v2_cache/          code/v2 이미지 캐시 (<fingerprint>.u8 + .json)
/local_datasets/$USER/pm224_v2_links/          (선택) 기존 로더용 subsets/<r>/conditions/<cond>/{train,val,test}/<class>/
/data/$USER/pm224_v2_artifacts/<run_id>/       비공개 산출물 (checkpoint, logits, 노출 기록)
```

- 전달본 조건 폴더는 **상대 symlink**다 (hardlink 아님). Linux tar로 풀고 `pool/`과 `conditions/`를 따로 옮기지 않는다.
- 서버 경로·계정은 설정 파일에 커밋하지 않는다. 모든 경로는 CLI 인자나 job 스크립트 변수로 준다.
- 학습 입력은 manifest가 허용한 ID로만 정한다. 디렉터리 glob 결과로 학습셋을 정하지 않는다.
- 캐시 키 = data_version + (ID, pixel_sha256) 목록 + shape의 SHA256. subset 이름이 같아도 내용이 다르면 다른 캐시다.
  캐시를 만들 때 이미지마다 픽셀 해시를 다시 확인한다. 미완성·불일치 캐시는 거부한다(자동 삭제하지 않음).
- 기존 로더용 val 링크 폴더는 공식 val 전체다. P2의 val 역할 분할은 manifest 기반 로더(`code/v2`)에서만 적용된다.

## 6. 생성본 (C)

생성 엔진은 이 저장소 범위 밖이다. 생성본을 쓰려면 `generated_manifests/<gen_version>/<subset>/`에 다음을 둔다.

- `generated.csv` (열: `v2.manifests.GEN_COLUMNS`): `generated_id`, `gen_version`, `generation_config_hash`, `parent_original_id`,
  `slot_j`(1..19), `attempt`, `gen_seed`, 모델·프롬프트·파라미터, 부모·생성 픽셀 해시, `qc_auto`, `qc_human_a`, `qc_human_b`
  (사람이 본 것만, 기본 `not_reviewed`), `qc_model_agree`, `status`, `replaced_from`, `relative_path`.
- `binding_<cond>.json`: `gen_version`, `generation_config_hash`, `subset_id`, `cond`, `max_attempts_per_parent_slot`(양의 정수,
  생성 전에 정함), `max_slot`, `provenance`(`generator_finetune_original_ids`, `qc_selection_original_ids`, `pretrained_model_history`).

학습 전 검사(`v2.manifests.validate_generated`): 부모가 조건의 TUM 안, 원본당 slot 1..k−1의 accepted가 정확히 하나씩,
같은 ID로 내용 변경 금지, 시도 한도, provenance에 val/test 또는 조건 밖 TUM이 있으면 거부. 부모 픽셀을 그대로 복사한
생성본은 테스트(`--fixture-mode`)에서만 허용된다. 작은 k는 큰 k의 앞 slot을 쓴다.
