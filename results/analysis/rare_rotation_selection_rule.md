# 희소 클래스 돌리기: 최종 방법 선택 규칙 (확정 2026-11-12, 보민·현아·철민 확인)

작성 2026-11-12, 보민. 수정 2026-11-12, 현아.
**시드 44·55 결과를 보기 전에** 정해 두는 규칙이다. 다만 Balanced Softmax(+ stain 포함) 6개 방법의 시드 11·22·33 결과는 이 규칙을 정하는 시점에 이미 본 상태였으므로, 완전히 사전에 정한 규칙은 아니다. 이 사실을 기록에 남긴다.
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
4. 시드와 순서: 단계를 나눈다.
   - 1단계: 6개 방법을 모두 시드 11·22·33(27쌍)으로 비교해 위 기준 1~3으로 최종 후보 2개를 정한다. 현재 후보는 Balanced Softmax와 Balanced Softmax + stain이다.
   - 2단계: 후보 2개만 시드 44·55를 추가해 5시드(45쌍)로 다시 비교하고, 기준 1~3을 5시드 값으로 적용해 최종 1개를 정한다.
   - 시드 44·55를 돌린 방법은 후보 2개뿐이므로, 6개 방법을 한꺼번에 5시드로 `summarize.py`에 넣지 않는다. 시드 목록이 맞지 않는 방법은 '미완성'으로 비교에서 빠진다.

## 계산 방법
1단계: `code/bomin/rare_rotation/summarize.py --json-dir <6개 방법의 평가 JSON 폴더들> --split ext_val --seeds 11 22 33 --baseline "<비교 기준>"`
2단계: `code/bomin/rare_rotation/summarize.py --json-dir <후보 2개의 평가 JSON 폴더들> --split ext_val --seeds 11 22 33 44 55 --baseline "<후보 중 하나>"`

## 참고: 지금까지 본 3시드 결과 (탐색용, 이 규칙을 정하기 전)
ext_val에서 Balanced Softmax + stain의 9클래스 평균 희소 recall은 Balanced Softmax보다 +0.56%p로 차이가 유의하지 않았고(p=0.48), 희소 외 F1은 +1.00%p였다. 원래 val(`val_select`)에서는 방향이 반대였다(희소 recall −0.41%p, p=0.21). 기준 3(동점 처리)이 적용되는 상황이며, 2단계에서 시드를 늘린 뒤 다시 판단한다.

## 2단계 결과와 선택 (잠금, 2026-11-12)
규칙 확정(main 4dd39be) 뒤 시드 44·55를 포함해 계산했다. 자세한 수치와 입력 파일 해시는 `reports/bomin/rare_rotation/final_selection_lock.json`.

- 희소 recall(5시드 평균): Balanced Softmax + stain 89.6% / Balanced Softmax 89.0%
- 기준 2: 둘 다 희소 외 F1이 CE(91.0%)보다 높아 통과
- 기준 3: 희소 recall 차이 +0.59%p, p=0.458(45쌍)로 유의하지 않음 → 희소 외 F1이 높은 쪽(93.0% vs 91.9%)
- **최종 방법: Balanced Softmax + HED stain jitter (`balanced_softmax`, `P2-cos-sj-strong`)**
- 이 시점까지 ext_test와 공식 test 전체는 어느 방법에 대해서도 열지 않았다.
