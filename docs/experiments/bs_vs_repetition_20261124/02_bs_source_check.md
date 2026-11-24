# 2차 조사: BS 연결과 필요한 원자료

2026-11-24. 기존 CSV와 반복 JSON을 대조했다. 새 학습·서버 평가 없음.

## 확인 결과

[손실 CSV](../../../reports/cheolmin/loss_metrics.csv)의 source=abcdef, arm=A(CE), split=test와 [반복 JSON](../../../results/imported/cheolmin_oversampling.runs.json)의 A를 시드 11·22·33·44·55별로 비교했다.

TUM recall, precision, F1, 비TUM macro-F1, 전체 macro-F1 **25개 값이 정확히 일치**했다. 같은 CE 기준선이라는 설명과 일치한다. 단, 집계 지표 일치가 전체 혼동행렬·사진별 예측·학습 설정의 동일성까지 증명하지는 않는다.

## 종양 누락과 오탐

공식 test의 실제 TUM은 1,233장, 비TUM은 5,947장. 아래는 시드별 값을 계산한 뒤 평균한 결과다.

| 조건 | TUM recall | TUM precision | 종양 누락(FN) | 비종양을 종양으로 예측(FP) |
|---|---:|---:|---:|---:|
| CE | 84.70% | 99.51% | 188.6 | 5.2 |
| BS | 92.91% | 97.62% | 87.4 | 28.2 |

CSV의 반올림 전 recall과 precision으로 TP=recall×1,233, FN=1,233−TP, FP=TP/precision−TP를 시드별 복원했다. 정수 가까운 값을 반올림한 뒤 평균했으며 평균 precision에서 FP를 계산하지 않았다.

BS는 CE보다 평균 101.2장 적게 놓치지만 오탐은 23.0장 늘어난다. 이는 누락 감소와 오탐 증가의 교환관계다. 임상적으로 허용 가능한지는 이 실험만으로 판단하지 않는다. 이 결과만으로 BS가 단순히 점수만 올렸다고 확정하거나 구별 능력이 개선됐다고 확정하지 않는다.

## 아직 없는 것

GitHub main의 reports/cheolmin에는 집계 CSV와 선택 결과가 있으나 ABCDEF A/B의 원본 9×9 혼동행렬을 찾지 못했다. 로컬 Downloads 및 프로젝트 폴더의 test.json 목록과 두 results 압축 패키지도 확인했으며 해당 패키지는 반복·색 증강 결과였다. 다른 위치나 서버에 없다는 뜻은 아니다.

[평가 저장 코드](../../../code/cheolmin/abcdef/run.py)는 결과 루트 아래 `<seed>/<arm>/test.json`에 평가를 저장한다. 실제 결과 루트는 여기서 추측하지 않는다.

필요한 최소 자료:
- 시드 11,22,33,44,55의 `A/test.json`(CE)과 `B/test.json`(BS): 총 10개.
- 혼동행렬과 클래스 순서, 평가 표본 수·sample_order_hash, checkpoint/update가 포함되는지 확인.
- 없다면 기존 체크포인트로 평가만 다시 해서 집계 JSON을 생성할 수 있다. 새 학습은 아직 필요하지 않다.
- checkpoint, logits, 이미지, 비공개 로그는 GitHub에 올리지 않는다. JSON도 개인정보·서버 경로 등 비공개 내용을 제거한 공유본만 올린다.

## 원자료를 받으면 할 일

1. 반복 A와 ABCDEF A의 시드별 9×9 혼동행렬 및 평가 식별자를 대조한다.
2. BS의 TUM→NORM·LYM·DEB를 1차 분석 표에 연결한다.
3. BS의 FP가 실제 어떤 클래스에서 생겼는지도 함께 확인한다.
4. 개별 예측 ID가 없으면 오류 전이(같은 사진을 고쳤는지)는 주장하지 않는다.
5. train/validation 점수 분포 분석은 별도 자료 확보 후 진행한다.

현재 결론: CE 기준선의 주요 지표 연결과 BS의 누락·오탐 대조까지 완료. **BS의 오류 목적지 분석은 원본 혼동행렬 확보 대기**다.
