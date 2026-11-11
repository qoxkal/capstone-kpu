# 희소 클래스 돌리기 실험 경과 (손실·보정 방법 비교)

기준 시각: 2026-11-11 22:36. 작성: 현아(손실 함수 파트). 서버에서 도는 job은 시간이 지나면 상태가 바뀌므로, 최신 상태는 `results/`와 `reports/`의 파일이 기준이다.
이 문서의 수치는 **탐색용 검증 자료(ext_val)** 결과이며 최종 test 성능으로 보고하지 않는다.

## 1. 무엇을 하고 있나

TUM 하나만 희소(50장)로 만들어 비교하면 결론이 TUM에만 맞을 수 있다. 그래서 9개 클래스를 하나씩 희소(50장, 나머지 8개는 1,000장)로 바꿔 같은 방식으로 반복하고, 희소 클래스 recall을 9개 평균으로 방법끼리 비교한다.
(교수님 미팅 기록과 팀 계획서 「희소 클래스 분류 성능 개선을 위한 손실·보정 방법 비교 실험 계획서」(2026-11-10) 기준. 미팅 발언 원문과의 대조는 아직 안 했다.)

두 갈래:
1. 사후 판정 기준 조정(TUM 점수에 상수를 더하는 방식)으로 얻던 효과를 학습 중 손실에서 얻을 수 있는지 본다 → Balanced Softmax, LDAM-DRW 등.
2. 희소 조건을 클래스별로 반복해 평균 성능으로 비교한다 → 이 문서의 실험 틀.

## 2. 공통 조건 (모든 방법이 같아야 비교가 된다)

| 항목 | 값 |
|---|---|
| 프로토콜 | `P2-cos` (ImageNet 사전학습 ResNet-18, cosine 분류층 s=30, AdamW lr 3e-4, wd 1e-4, batch 64) |
| 학습량 | 4,200 update, 마지막 체크포인트(last) 평가 |
| 희소 조건 | `adi_0050` … `str_0050`, TUM은 `tum_0050` (그 클래스만 50장), 부분집합 `r101` |
| 시드 | 11, 22, 33 |
| 평가 | 원래 val(`val_select`), 색 변화 val(`val_select_cs`), 추가 val(`ext_val`). ext_val은 공식 test에서 떼어 둔 탐색 자료 |
| 주 지표 | 희소 클래스 recall의 9개 평균, 보조 지표 희소 외 클래스 F1 |

주의: 이 조건의 run.json과 요약표에서 `tum_*`로 시작하는 열(`tum_f1`, `tum_recall` 등)은 항상 **TUM 클래스** 값이다. TUM이 희소가 아닌 조건에서는 1,000장짜리 정상 클래스라 희소 클래스 성능이 아니다. 희소 클래스 성능은 `rare_recall`, `rare_f1`, `rare_precision`(요약표의 "희소 recall")을 본다.
또 run.json의 `ckpt_rule` 필드는 `best_val_select_macro_f1`로 적혀 있지만, 이 실험의 평가는 평가 JSON의 `checkpoint: last, checkpoint_update: 4200`을 쓴다.

## 3. 방법별 진행 (희소 9클래스 × 시드 3)

| 방법 | 담당 | 상태 (2026-11-11 22:36) | 근거 |
|---|---|---|---|
| LDAM-DRW | 보민 | 학습·평가 27 run 완료 | PR #28, `reports/bomin/rare_rotation/ldam_drw_P2-cos/` |
| Balanced Softmax | 현아 | 코드 병합(PR #27). 서버 학습: adi·back·deb 완료, lym·muc·mus 실행 중, norm·str·tum 대기 | job 218907(완료), 218934(실행 중), 218935(대기) |
| CE 기준선 | 현아 | 서버 job 제출·대기 중 (3묶음) | job 218936~218938 |
| WCE, CB | 현아 | 이 틀로는 아직 안 돌림 (TUM 50장 결과만 있음) | 팀과 포함 여부 협의 필요 |
| ARCE, CE+DRW | 보민 | TUM 50장 별도 실험만 있음 (희소 9클래스 틀은 미실행) | PR #26 |

방법 이름 `balanced_softmax`는 `code/v2/ids.py`의 `METHODS`에 등록됐고, 설명서는 `docs/BALANCED_SOFTMAX_V2.md`다. 학습 손실은 `CE(30·cos + log n_c, y)`(τ=1 고정), 평가는 보정 없는 원래 점수를 쓴다.

## 4. 지금까지 나온 결과 (ext_val, 시드 3 평균, 희소 클래스 recall %)

| 클래스 | LDAM-DRW (보민) | Balanced Softmax (현아) | CE 기준선 |
|---|---:|---:|---:|
| ADI | 97.7 | 99.2 | 미완 |
| BACK | 99.9 | 99.9 | 미완 |
| DEB | 86.8 | 95.1 (시드 편차 ±3.9) | 미완 |
| LYM | 82.0 | 미완 | 미완 |
| MUC | 92.4 | 미완 | 미완 |
| MUS | 79.5 | 미완 | 미완 |
| NORM | 94.4 | 미완 | 미완 |
| STR | 52.9 | 미완 | 미완 |
| TUM | 92.3 | 미완 | 미완 |
| 9개 평균 | 86.4 (희소 외 F1 91.3) | 미완 | 미완 |

- Balanced Softmax는 지금까지 3개 클래스만 나왔다. 이 3개에서는 LDAM-DRW와 같거나 높지만, 클래스 수와 시드 수가 적고 DEB는 시드 사이 편차가 커서 결론을 내지 않는다.
- CE 기준선이 끝나야 `code/bomin/rare_rotation/summarize.py --baseline`의 같은 (클래스, 시드) 쌍 비교를 쓸 수 있다.
- 숫자는 서버 출력과 저장소의 평가 JSON에서 옮겼다. `미완` 칸은 아직 결과가 없는 것이며 추정해서 채우지 않았다.

참고(다른 조건, 재사용 불가): 철민이 TUM 50장·linear head·FP32·5시드로 돌린 Balanced Softmax(B) 5시드 test 평균은 TUM recall 92.9%, precision 97.6%로 같은 틀의 CE(A) 84.7%, 99.5%보다 recall이 높고 precision이 낮았다(`reports/cheolmin/README.md`). 이 결과는 test를 전용 평가기로 읽은 과거 분석이고 cosine head가 아니므로 위 표의 cosine 결과로 쓰지 않는다.

## 5. 이번에 병합된 PR

| PR | 내용 |
|---|---|
| #22 | 철민: ABCDEF·fp32 손실 코드, 결과 표, 설명서 업로드 |
| #23 | 현아: TUM AP 쌍 비교, TUM→NORM 사진 보기 스크립트 |
| #24 | 보민: 희소 클래스 돌리기 조건(`adi_0050`…`str_0050`), 요약·제출 스크립트 |
| #25 | 현아: stain jitter 추가 분석 CSV 11개 |
| #26 | 보민: `P2-sj-strong` 프로토콜, ARCE+stain·CE+DRW TUM 50장 결과 |
| #27 | 현아: v2에 `balanced_softmax` 추가 (공통 코드, 팀원 리뷰 요청 필요) |
| #28 | 보민: LDAM-DRW 희소 클래스 27 run, 요약 스크립트가 run별 JSON을 읽도록 수정 |

## 6. 아직 정해지지 않은 것

- CE 기준선의 선택·평가 기준(마지막 체크포인트 고정, val 기준 선택)을 팀이 확정해야 한다.
- Balanced Softmax의 τ를 1로 고정할지, cosine head 외에 linear head 버전을 따로 볼지.
- WCE·CB를 희소 9클래스 틀에 포함할지.
- 추가 val(ext_val)의 사용 이력을 정리하고, 최종 보고에서 쓸 독립 평가 자료를 정할지. 지금 ext_val은 탐색용이다.
- #27(공통 코드)에 대한 팀원 리뷰가 아직 없다.

## 7. 다음 할 일

1. 서버 job(BS 두 묶음, CE 세 묶음)이 끝나면 run.json과 평가 JSON을 받아 `results/hyeona/`, `reports/hyeona/rare_rotation/`에 올린다.
2. `summarize.py --json-dir` 로 BS·CE·LDAM-DRW를 같은 표에 놓고 기준 대비 쌍 비교를 한다.
3. 위 §6의 합의 사항을 팀과 정리하고, 이 문서의 표를 최신으로 갱신한다.
