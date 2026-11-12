# 희소 클래스 돌리기: 최종 방법 선택 규칙 (초안, 팀 확정 전)

작성 2026-11-12, 보민. **Balanced Softmax + stain 결과와 시드 44·55 결과를 보기 전에** 정해 두는 규칙이다.
확정되면 이 줄을 "확정 (날짜, 확인한 사람)"으로 바꾸고, 이후에는 고치지 않는다. 바꿔야 하면 새 파일로 만들고 이유를 적는다.

## 비교 대상
CE(기준 세트: 현아 CE), CE+DRW, LDAM-DRW, LDAM-DRW + stain, Balanced Softmax, Balanced Softmax + stain.
모두 `P2-cos` 또는 `P2-cos-sj-strong`, r101, 희소 클래스 돌리기 9조건(`*_0050`), 마지막 체크포인트(4,200 update).

## 평가 자료
- 선택에 쓰는 자료: **다른 출처 val**(`ext_val`, 공식 test를 클래스별로 절반 나눈 것, `code/bomin/ext_val/ext_split.json`)
- 원래 val(`val_select`)은 방향이 같은지 확인용으로만 본다.
- 색 변화 val(`val_select_cs`)은 쓰지 않는다 (11/10 교수님 피드백: 학습 증강과 같은 변환이라 새로운 근거가 아님).
- 공식 test의 나머지 절반(`ext_test`)과 공식 test 전체는 **선택이 끝나고 이 문서를 확정한 뒤에** 한 번만 연다.

## 기준
1. **주 기준**: 9클래스 평균 희소 클래스 recall (`rare_recall`)이 가장 높은 방법
2. **보조 기준**: 9클래스 평균 희소 외 클래스 F1 (`non_rare_macro_f1`)이 CE보다 1%p 넘게 낮으면 제외
3. **동점 처리**: 1등과 2등의 희소 recall 차이가 같은 (클래스, 시드)끼리 짝지은 paired t에서 유의하지 않으면(p ≥ 0.05), 희소 외 F1이 더 높은 쪽을 고른다
4. 시드: 최종 후보 2개(Balanced Softmax, Balanced Softmax + stain)는 시드 11·22·33·44·55, 나머지는 11·22·33으로 비교한다. 후보끼리의 최종 비교는 5시드(45쌍)로 한다.

## 계산 방법
`code/bomin/rare_rotation/summarize.py --json-dir <방법별 평가 JSON 폴더들> --split ext_val --seeds 11 22 33 44 55 --baseline "<비교 기준>"`
