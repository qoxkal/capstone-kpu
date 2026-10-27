# 현아 학습 코드 (손실 함수 파트)

결과(`results/hyeona/...`)를 만든 학습 스크립트. 읽고 비교하는 용도로 올렸다.

- `train_path_v6.py`: 학습·평가. 사용 예는 파일 맨 위 설명 참고 (철민 님 설정 재현 옵션 포함).
- `dataset_path.py`: 데이터 로더. 서버 경로는 넣지 않았다. 환경변수 `PATHMNIST_ROOT`, `PATHMNIST_CACHE` 로 지정한다.
- `model.py`: ImageNet1K_V1 사전학습 ResNet-18, 마지막 층은 일반 `nn.Linear`.
- `losses.py`: CE / CB / Focal / CB×Focal. Weighted CE는 `train_path_v6.py` 안에서 만든다.
