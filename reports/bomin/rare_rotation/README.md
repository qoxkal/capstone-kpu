# 보민: 희소 클래스 돌리기 평가 결과 (다른 출처 val 포함)

| 폴더 | 방법 | run | 비고 |
|---|---|---|---|
| `ldam_drw_P2-cos/` | LDAM-DRW | 9클래스 × 시드 11·22·33 (27) | 기준 세트 |
| `ce_P2-cos/` | CE | 9클래스 × 시드 11·22·33 (27) | **audit replicate** (아래) |

## CE는 audit replicate
CE 기준선은 현아님(`reports/hyeona/rare_rotation/ce_P2-cos/`, PR #30)과 보민이 같은 설정으로 각각 돌렸다.
두 run 묶음은 `experiment_key`가 같고(설정 동일), GPU 연산의 비결정성 때문에 체크포인트만 조금 다르다.

- 11/12 팀에서 결과를 보기 전 규칙으로 정함: **먼저 main에 들어간 현아님 CE를 기준 세트**로 쓰고, 보민 CE는 재현 확인(audit) 기록으로 둔다.
- 다른 출처 val 9클래스 평균 희소 recall: 현아님 CE 80.8%, 보민 CE 80.6% → 같은 설정을 두 번 돌렸을 때의 흔들림 예시.
- 이 폴더의 `summary_ext_val.csv`, `summary_val_select.csv`는 보민 CE와 LDAM-DRW를 비교한 표다. 팀 최종 비교표는 기준 세트(현아님 CE)로 다시 낸다.
