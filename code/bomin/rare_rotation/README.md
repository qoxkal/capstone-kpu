# 희소 클래스 돌리기 (rare-class rotation)

11/10 교수님 제안: TUM 하나만 희소하게 만들면 결론이 TUM에만 해당할 수 있다.
PathMNIST의 9개 클래스를 **하나씩** 희소 클래스로 만들어 같은 실험을 하고, 희소 클래스 recall을 **9개 평균**으로 비교한다.

## 설계

| 항목 | 값 |
|---|---|
| 데이터 | 전달본 풀(클래스당 1,000장) 그대로. 희소 클래스만 앞 50장, 나머지 8개 클래스는 1,000장 (총 8,050장) |
| 조건 이름 `cond` | `adi_0050`, `back_0050`, `deb_0050`, `lym_0050`, `muc_0050`, `mus_0050`, `norm_0050`, `str_0050` + 기존 `tum_0050` |
| 50장 고르는 규칙 | 클래스 c마다 `sorted(source_index)` → `PCG64(SeedSequence([101, c]))` 순열의 앞 50장. TUM의 r101 규칙과 같다 (c=8이면 기존 `tum_order.json`과 같음을 도구가 매번 확인) |
| 순서 파일 | `data_manifests/pm224_v2_p11/rare_orders/r101.json` (동결, `tools/build_rare_orders.py`로 만듦) |
| 부분집합·시드 | `r101`, 시드 11·22·33 (최종 후보만 5시드로 늘릴 예정) |
| 학습 | `code/v2/train.py` 그대로 (P2 / P2-cos 프로토콜, 4,200 update). exposure 1, orig, Mixup 없음만 허용 |
| 체크포인트 | 마지막(`last.pt`, 4,200 update) |
| 평가 | `code/bomin/ext_val/eval_extval.py`: 원래 val(`val_select`), 색 변화 val, 다른 출처 val(`ext_val`, 공식 test 절반). `ext_test`는 열지 않음 |
| 주 지표 | 9개 클래스 평균 **희소 클래스 recall** (`rare_recall`, 다른 출처 val) |
| 보조 지표 | 9개 클래스 평균 **희소 외 클래스 F1** (`non_rare_macro_f1`) |
| 비교 | 같은 (클래스, 시드)끼리 짝지은 차이, 27쌍, 양측 paired t (`summarize.py`) |

TUM 조건(`tum_*`, `balanced_1000`)의 학습 목록·plan_hash·run_uid는 이 변경 전과 같다 (테스트로 확인). 기존 결과는 다시 돌리지 않아도 된다.

## 담당 (11/10 정함)

| 방법 | 담당 |
|---|---|
| LDAM-DRW (+ stain) | 보민 |
| Balanced Softmax | 현아님 (`balanced_softmax`, v2 `METHODS`에 추가됨(PR #27), 설명서 `docs/BALANCED_SOFTMAX_V2.md`) |
| CE 기준선 | 현아님 (P2-cos, 9개 클래스 × 시드 3개. 선택·평가 기준은 팀 확인 필요) |

## 실행 순서 (Seraph, master에서는 sbatch 제출만)

1. 저장소 갱신 (서버 창):
   `cd /data/$USER/capstone-kpu-main && git pull`
2. 학습 + 평가 job 제출 (서버 창, 한 방법씩). 저장소 맨 위 폴더에서 `mkdir -p logs`가 되어 있어야 한다:
   ```
   OWNER=bomin METHOD=ldam_drw PROTOCOL=configs/protocol_p2_cos.json PY=/data/$USER/envs/v2/bin/python \
     sbatch -p <파티션> -w <노드> --time=<시간> scripts/seraph/rare_rotation.sbatch
   ```
   - 8조건 × 3시드 = 24 run, 1 run 약 25분 → 약 10시간. 시간 한도가 짧으면 `CONDS="adi_0050 back_0050 deb_0050"`처럼 나눠 제출.
   - 같은 명령을 다시 제출하면 끝난 run은 건너뛰고 남은 것만 돈다.
   - 평가 결과: `/data/$USER/rare_rotation_extval/<method>_<protocol>/per_run.csv` (logits npz는 서버에만).
3. TUM(`tum_0050`)은 job의 기본 조건 목록에 들어 있다. 같은 방법·프로토콜로 이미 학습한 TUM run이 있으면 학습은 건너뛰고
   같은 평가 스크립트로만 다시 잰다. 없으면 TUM도 새로 학습한다.
4. 평가 결과 올리기 (서버 창, git과 cp만): run별 평가 JSON(지표만, logits 없음)을 저장소로 복사해 학습 기록과 함께 커밋한다.
   ```
   mkdir -p reports/bomin/rare_rotation/<method>_<protocol>
   cp /data/$USER/rare_rotation_extval/<method>_<protocol>/*.json reports/bomin/rare_rotation/<method>_<protocol>/
   ```
   (같은 폴더의 `per_run.csv`는 마지막 job 것만 남으므로 쓰지 않는다)
5. 요약 (내 컴퓨터, JSON만 읽음):
   ```
   python code/bomin/rare_rotation/summarize.py --json-dir reports/bomin/rare_rotation/ldam_drw_P2-cos reports/bomin/rare_rotation/ce_P2-cos \
       --split ext_val --baseline "ce P2-cos" --out reports/bomin/rare_rotation/summary_ext_val.csv
   ```

## 공유 상태

- 코드·설정: 이 PR (아직 서버 실행 전)
- 결과: 없음 (실행 전)
- 서버에서만 가능한 검사(실제 이미지로 학습·평가 smoke)는 아직 하지 않았다.

## 알아 둘 것

- 대시보드(`tools/collect.py`)는 TUM 장수(`tum_n`)로 묶기 때문에 새 조건 run은 대시보드에 나오지 않는다. 비교는 `summarize.py` 표로 한다.
- 다른 출처 val의 클래스별 장수가 다르다 (예: DEB 169장, STR 210장, TUM 616장). 장수가 적은 클래스는 recall이 더 흔들린다.
- run.json의 `tum_*` 지표는 항상 TUM 기준이다. 희소 클래스 기준 지표는 `eval_extval.py` 출력의 `rare_*` 열을 본다.
