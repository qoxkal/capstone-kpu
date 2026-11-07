# WCE·CB cosine stain jitter 검증 결과

PathMNIST 224, tum_0050, r101, 8,050개 학습 항목. WCE(p=1), CB(beta=0.999), cosine 분류층, 4,200 successful updates, 시드 11·22·33·44·55. 학습 코드: 4ada1787659c2d975fb1a3a6ba548e85720a2b64.

## 파일
- base_strong_per_run.csv: 기본/strong 20개 실행 × 평가 3종 = 60행.
- light_per_run.csv: light 10개 실행 × 평가 3종 = 30행.
- index.html: 인터넷 없이 열리는 인터랙티브 비교 페이지. 평균, 시드별 값, 짝 변화량, 표본 표준편차를 표시한다. 신뢰구간이나 유의성 검정은 표시하지 않는다.
- 학습 원본: results/hyeona/{wce,cb}/ 아래 P2-cos, P2-cos-sj-light, P2-cos-sj-strong run.json 30개. 원본 값은 수정하지 않았다.

## 비교 조건
모든 조건에 기본 뒤집기·회전을 적용한다. base는 stain jitter 없음, light는 sigma=0.05, strong은 sigma=0.10. 두 증강은 bias=0, p=1이다. 각각 configs/protocol_p2_cos.json, protocol_p2_cos_sj_light.json, protocol_p2_cos_sj_strong.json을 사용했다.

평가는 마지막 4,200회 체크포인트 기준이다. val_select는 원래 검증, val_select_cs는 인공 색 변화 검증, ext_val은 공식 test 일부를 팀의 추가 검증용으로 사용한 자료다. 분할은 code/bomin/ext_val/ext_split.json을 사용한 것으로 인계됐다. 이 PR의 감사는 학습 기록과 집계 CSV 대조이며 개별 평가 사진·예측을 재검산한 것은 아니다.

## 결과: base 대비 TUM recall 변화 (%p)
|방법|자료|light|strong|
|---|---|---:|---:|
|WCE|원래 val|-0.49|-0.44|
|WCE|색 변화 val|+1.00|+2.65|
|WCE|ext_val|-2.99|-1.36|
|CB|원래 val|-0.02|-0.56|
|CB|색 변화 val|+1.89|+2.93|
|CB|ext_val|-2.21|-0.29|

색 변화 val에서는 strong이 두 손실 모두 5시드 전부 TUM recall을 개선했다. ext_val TUM recall 평균은 어느 증강 조건에서도 base를 넘지 않았다. ext_val Macro-F1은 WCE light -0.41/strong +0.58%p, CB light +0.66/strong +0.70%p다. CB light의 ext_val Macro-F1은 5시드 모두 상승했다. 전체 분류 성능과 TUM 성능을 구분해서 해석해야 한다. 강도 증가가 모든 자료·지표를 개선한다고 일반화하지 않는다.

## 검산과 한계
- 30개 실행, 90개 평가행, 시드 누락·중복 없음.
- 30개 run 모두 trained, 4,200 successful updates, cosine, 동일 코드 버전, code_dirty=false.
- 각 run 마지막 val_select와 CSV의 공통 지표는 정확히 일치.
- CSV의 TUM F1, Macro-F1, balanced_acc 계산 관계 일치.
- 시드 5개와 r101 하나의 결과이며 환자·기관 변동을 대표하지 않는다. 통계적 유의성은 이 PR에서 검정하지 않았다.
- 평가 사진 수는 recall 소수값에서 역산하지 않는다.
- 최종 test 결과가 아니다. 공식 test 일부를 방법 선택에 사용했고 초기 전체 test 관찰 이력도 있다. 잔여 분할을 프로젝트 전체에서 미관찰 데이터라고 부르지 않는다.
- 원래 선형 P2 WCE·CB 결과와 별도 조건이며 교체하지 않는다.

공통 코드·프로토콜은 변경하지 않는다. 기존 결과를 다시 돌릴 필요는 없다. 체크포인트, logits/특징, 데이터, 서버 로그는 포함하지 않는다.
