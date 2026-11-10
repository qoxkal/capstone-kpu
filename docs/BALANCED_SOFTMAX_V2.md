# Balanced Softmax: 희소 클래스 회전 실험

담당: 현아. 실행 이름은 `balanced_softmax` (사용자 확인, 2026-11-11).

## 계산과 비교 조건

- 학습 손실: `CE(z + log(n_c), y)`, tau=1 고정.
- P2-cos에서는 `z = 30 * raw_cosine`. **30을 먼저 곱하고 log(n_c)를 더한다.**
- 평가는 기존 `effective_logits`인 z 그대로 사용한다. log(n_c)를 추가하거나 다시 빼지 않는다.
- n_c는 실제 학습 계획의 unique 원본 개수다. `loss_params`에 개수·tau·보정 방식이 저장된다.
- 이번 구현은 exposure=1, orig, Mixup 없음만 지원한다. 반복 노출·생성본·weight-basis override는 거절한다.
- P2-cos의 GPU FP16 AMP, 시드·학습량·기본 증강을 보민 LDAM과 동일하게 유지한다.
- 학습 프로토콜 JSON과 기존 결과는 수정하지 않는다. 새 방법 이름으로 별도 run이 만들어진다.
- 철민의 선형 FP32 BS는 다른 조건이므로 cosine BS의 TUM 결과로 재사용할 수 없다.

## 실행 순서

공통 코드 변경이므로 PR 리뷰 후 서버의 코드를 갱신한다. 아래는 사용자 실행용이며 AI가 서버에서 실행하지 않는다. 저장소 루트에서 실행하고, PY·파티션·자원 옵션은 실제 승인된 환경에 맞춘다.

먼저 기존 `run_v2.sbatch`로 140 update만 점검한다. smoke는 성능 비교가 아니며 정식 결과 기록을 만들지 않는다.

```bash
OWNER=hyeona METHOD=balanced_softmax COND=tum_0050 SUBSET=r101 SEED=11 \
PROTOCOL=configs/protocol_p2_cos.json SMOKE_UPDATES=140 \
sbatch scripts/seraph/run_v2.sbatch
```

GPU 로그에서 손실·AMP skip·종료 상태를 확인한 뒤, 실제 이미지의 짧은 점검이 통과하면 본 학습을 진행한다.

```bash
OWNER=hyeona METHOD=balanced_softmax PROTOCOL=configs/protocol_p2_cos.json \
sbatch scripts/seraph/rare_rotation.sbatch
```

기본 목록은 TUM 포함 9조건 × 시드 11·22·33 = **27 run**이다. 새 cosine BS는 TUM도 학습해야 한다. 시간 한도가 부족하면 `CONDS`와 `SEEDS`로 나눠 제출한다. 기본 job 시간 안에 모두 끝난다고 가정하지 않는다. 일반 실행에 `SMOKE_UPDATES`를 넘기지 않는다.

공통 job은 학습 후 원래 val·색 변화 val·추가 val을 평가한다. 추가 val은 공식 test에서 떼어 둔 탐색 자료이며 최종 독립 test 성능으로 부르지 않는다. 희소 클래스별 비교는 `rare_recall`, `rare_precision`, `rare_f1` 등 실제 평가기가 제공하는 열을 확인해 사용한다. `tum_*`는 항상 TUM을 뜻한다.

## 검증과 한계

- 로컬 합성 데이터 테스트: 손실·그래디언트의 확률식 대조, 균형 개수에서 CE 동등성, 희소 클래스 위치 변경, cosine 배율, 입력 검증, 평가 점수 불변, 중단·재개 일치.
- 기존 프로토콜 해시와 기존 방법 테스트를 함께 검사한다.
- 실제 서버 GPU FP16 실행 및 실제 데이터 학습은 로컬 테스트로 대체되지 않는다. 학습 결과는 아직 없다.
- CE 기준선 담당은 팀 합의가 필요하다. BS와 동일한 P2-cos·데이터 목록·시드·last@4200 조건으로 비교한다.

기존 결과 재실행: 기존 방법의 계산과 프로토콜은 바꾸지 않으므로 필요 없음. 새 BS 방법만 새로 학습한다.
