# 희소 클래스 돌리기 실험 경과 (손실·보정 방법 비교)

기준 시각: 2026-11-12 01:15. 작성: 현아(손실 함수 파트). 서버에서 도는 job은 시간이 지나면 상태가 바뀌므로, 최신 상태는 `results/`와 `reports/`의 파일이 기준이다.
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

| 방법 | 담당 | 상태 (2026-11-12 16:40) | 근거 |
|---|---|---|---|
| LDAM-DRW | 보민 | 학습·평가 27 run 완료 | PR #28, `reports/bomin/rare_rotation/ldam_drw_P2-cos/` |
| Balanced Softmax | 현아 | 학습·평가 27 run 완료 (코드는 PR #27) | `results/hyeona/balanced_softmax/`, `reports/hyeona/rare_rotation/balanced_softmax_P2-cos/` |
| CE 기준선 | 현아 | 학습·평가 27 run 완료 | `results/hyeona/ce/`, `reports/hyeona/rare_rotation/ce_P2-cos/` |
| WCE | 현아 | 학습·평가 27 run 완료 (job 218984~218986) | `reports/hyeona/rare_rotation/wce_P2-cos/` |
| CB | 현아 | 학습·평가 27 run 완료 (job 218987~218989) | `reports/hyeona/rare_rotation/cb_P2-cos/` |
| LDAM-DRW + 색 증강(sj_strong) | 보민 | 27 run 완료 | PR #38, `reports/bomin/rare_rotation/ldam_drw_P2-cos-sj-strong/` |
| Balanced Softmax + 색 증강(sj_strong) | 현아 | 27 run 완료 (job 219106~219108) | PR #42, `reports/hyeona/rare_rotation/balanced_softmax_P2-cos-sj-strong/` |
| CE+DRW | 보민 | 27 run 완료 | PR #40, `reports/bomin/rare_rotation/ce_drw_P2-cos/` |
| ARCE | 보민 | TUM 50장 별도 실험만 있음 (희소 9클래스 틀은 미실행) | PR #26 |

9클래스 평균 희소 recall과 희소 외 F1(`ext_val`, 탐색용, 시드 3개): CE 80.8/91.0, CB 83.9/91.8, CE+DRW 84.2/91.2, WCE 85.4/91.5, LDAM-DRW+색 증강 86.0/92.5, LDAM-DRW 86.4/91.3, Balanced Softmax 89.1/91.9, Balanced Softmax+색 증강 89.6/92.9. 최종 선택은 이 표로 하지 않고 별도 선택 규칙(PR #44)으로 정한다.

방법 이름 `balanced_softmax`는 `code/v2/ids.py`의 `METHODS`에 등록됐고, 설명서는 `docs/BALANCED_SOFTMAX_V2.md`다. 학습 손실은 `CE(30·cos + log n_c, y)`(τ=1 고정), 평가는 보정 없는 원래 점수를 쓴다.

## 4. 결과 (ext_val, 시드 3 평균)

희소 클래스 recall(%). 요약표 원본은 `reports/hyeona/rare_rotation/summary_*.csv`이고 `code/bomin/rare_rotation/summarize.py`로 만들었다.

| 방법 | ADI | BACK | DEB | LYM | MUC | MUS | NORM | STR | TUM | 9개 평균 | 희소 외 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CE (기준선) | 95.5 | 100.0 | 76.1 | 89.7 | 89.6 | 66.1 | 85.0 | 39.4 | 85.6 | 80.8 | 91.0 |
| LDAM-DRW (보민) | 97.7 | 99.9 | 86.8 | 82.0 | 92.4 | 79.5 | 94.4 | 52.9 | 92.3 | 86.4 | 91.3 |
| Balanced Softmax (현아) | 99.2 | 99.9 | 95.1 | 97.1 | 93.2 | 78.9 | 95.4 | 51.6 | 91.3 | 89.1 | 91.9 |

CE 대비 같은 (클래스, 시드) 27쌍 비교(%p, 양측 paired t):

| 방법 | 희소 recall | 올라간 쌍 | 희소 외 F1 |
|---|---:|---:|---:|
| Balanced Softmax | +8.31 (p=0.00008) | 23/27 | +0.88 (p=0.003) |
| LDAM-DRW | +5.66 (p=0.015) | 19/27 | +0.28 (p=0.31) |

Balanced Softmax 대비 LDAM-DRW 비교는 희소 recall 차이가 +2.65%p(BS가 높음, p=0.096, 17/27쌍), 희소 외 F1이 +0.59%p(p=0.046)다.

원래 val(`val_select`)과 색 변화 val(`val_select_cs`)에서도 두 방법 모두 CE보다 높았고 방향은 같다(희소 recall, BS: +4.01%p 27/27쌍, +5.08%p 26/27쌍).

**해석의 범위**
- Balanced Softmax와 LDAM-DRW는 모두 CE보다 희소 클래스 recall이 높았다. BS는 희소 외 클래스 F1도 함께 올랐다.
- BS와 LDAM-DRW의 차이는 희소 recall에서 통계적으로 확실하지 않다(p=0.096). 한 클래스(LYM: 97.1 vs 82.0)의 차이가 평균에 크게 기여한다. 방법 간 우열의 결론으로 쓰지 않는다.
- STR는 세 방법 모두 39~53%로 어렵다. 손실만으로는 한계가 있을 수 있다는 신호이며, 원인은 확인하지 못했다.
- 추가 val은 공식 test에서 떼어 낸 탐색용 자료이고 시드가 3개뿐이다. 최종 test 성능이 아니다.
- 학습·평가 파일은 모두 마지막 체크포인트(4200)이고, 평가 자료 식별값(`cc75b018…`)이 세 방법에서 같다.
- 숫자는 평가 JSON에서 요약 스크립트로 계산한 것이다. 손으로 옮기거나 어림한 값이 없다.

참고(다른 조건, 재사용 불가): 철민이 TUM 50장·linear head·FP32·5시드로 돌린 Balanced Softmax(B) 5시드 test 평균은 TUM recall 92.9%, precision 97.6%로 같은 틀의 CE(A) 84.7%, 99.5%보다 recall이 높고 precision이 낮았다(`reports/cheolmin/README.md`). 이 결과는 test를 전용 평가기로 읽은 과거 분석이고 cosine head가 아니므로 위 표와 섞지 않는다.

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

## 6. 정해진 것과 남은 것

정해진 것 (2026-11-12 팀 대화):
- Balanced Softmax τ=1 고정, 분류층은 cosine head로 고정한다.
- CE 기준 묶음은 현아 것을 쓴다. 보민 계정의 CE 27개는 audit 기록으로 둔다(같은 설정 재실행, 평균 차이 약 0.2%p).
- WCE·CB도 비교표에 넣는다(시드 3개).
- 시드 5개는 최종 후보 2개에만 쓴다.
- WCE·CB·색 증강(BS+색 증강 포함) 결과는 모두 올라와 있다.
- #27(공통 코드)은 보민이 리뷰했다.

정해진 것 (2026-11-13 이후):
- 선택 규칙은 11/12에 확정했다(PR #55).
- 2단계(BS vs BS+색 증강, 45쌍, ext_val): 희소 recall 89.0 vs 89.6(p=0.458, 차이 없음) → 동률 규칙으로 희소 외 F1이 높은 BS+색 증강을 최종 방법으로 잠갔다(PR #58).
- 최종 test는 한 번만 열었다. 현아 계정 153 run 완료(PR #62, `reports/hyeona/final_test/`).

남은 것:
- 보민 계정의 최종 test(CE+DRW, LDAM, LDAM+색 증강, BS 시드 44·55)를 올리고, `summarize.py --split ext_test / test_full`로 합친 표를 만든다.
- 11/17 교수님 미팅 자료를 만든다.
- ext_val의 사용 이력을 정리하고, 최종 보고에서 쓸 독립 평가 자료를 정한다. 지금 ext_val은 탐색용이다.
- 색 변형 자료(val_select_cs)는 참고용이다. 색 증강으로 학습한 모델에는 공정한 비교가 아니므로 결론에 쓰지 않는다.

## 7. 다음 할 일

1. (완료) 선택 규칙 확정, 2단계 비교, 최종 방법 잠금(PR #58).
2. (완료) 현아 계정 최종 test 153 run 업로드(PR #62).
3. 보민 계정 최종 test JSON을 `reports/bomin/final_test/`에 올린다.
4. (완료) BS + 색 증강 시드 11~55 학습 기록 45개를 `results/hyeona/balanced_softmax/`에 올렸다. 보민의 BS 시드 44·55는 보민 계정에서 올린다.
5. 혼동행렬(`reports/*/confusion/`)과 클래스별 평가 장수는 대시보드 ⑤ "오분류 방향"에서 본다. ext_val 기준이라 해석에만 쓴다.
