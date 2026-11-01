# Mixup B 대조군 비교 검토 자료

이 폴더는 공용 results/ 및 대시보드 입력과 분리한 탐색 분석 기록입니다.
test 평가, 선택 잠금 생성, 공용 비교 규칙 변경은 포함하지 않습니다.

## 포함 파일

- REPORT.md: 조건별 평균과 표본 표준편차, 39쌍의 seed별 비교표
- comparison.json: 4개 지표, 검사 결과, GPU 모델, 원본 SHA256
- records/B/: 정상 완료한 B 대조군 JSON 20개
- records/C/: 정상 완료 39개와 invalid_amp_skip 1개를 포함한 원본 JSON 40개
- compare_b_c.py: 분석 재현 코드
- SHA256SUMS.json: 이 파일을 제외한 패키지 파일의 SHA256

## 분석 범위

P2, CE, tum_0050, r101, seed 11/22/33/44/55, online mixup off입니다.
Mixup2는 k=2/4/10/20, Mixup3와 Mixup4는 k=2/4입니다.
val_select의 last@4200만 사용하며, 평균 차이는 C−B입니다.
Mixup4 k=2 seed 11은 invalid_amp_skip으로 제외하고 동일 seed 4쌍만 비교합니다.
해당 B 평균도 이 4개 seed만 사용합니다. 실패 기록은 감사용으로 보존합니다.
이 기록들을 공용 results/에 복사하거나 기존 생성본과 한꺼번에 선택 코드에 넣지 마세요.

60개 JSON의 스키마, run_uid 및 experiment_key, 조합 누락과 중복을 검사했습니다.
정상 완료 59개는 4200 attempted/successful updates, skipped=0을 만족합니다.
유효 39쌍의 데이터, 프로토콜, 계획, 초기 가중치, 샘플 및 증강 순서를 확인했습니다.
GPU 모델은 23쌍이 같고 16쌍은 다릅니다. 비트 단위 재현성을 주장하지 않습니다.
원본 JSON은 바이트 단위로 보존했습니다. 체크포인트 실물은 로컬 검증 대상에 없습니다.
검증 데이터로 여러 후보를 살펴본 탐색 분석이며 확정 분석이나 test 성능 주장이 아닙니다.
checkpoint, 생성 이미지, 서버 로그, 제출 ledger, 계정 및 인증 정보는 포함하지 않습니다.

## 재현

저장소 루트에서 Python 표준 라이브러리로 실행합니다. 출력은 저장소 밖의 새 폴더로 지정하세요.

```text
python docs/experiments/mixintra_validation_20261101/compare_b_c.py --repo . --b-root docs/experiments/mixintra_validation_20261101/records/B --c-root docs/experiments/mixintra_validation_20261101/records/C --out <저장소_밖_분석_폴더>
```

원 학습 코드 revision: 0de862efa444cfca9d0267de44bebcd0c7290fe7.
재현에는 해당 저장소의 code/v2/results.py와 의존하는 표준 라이브러리 모듈이 필요합니다.
팀 검토 후 별도 PR로 공유하고, 공용 결과 집계 연결은 후속 검토에서 결정합니다.
