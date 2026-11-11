# 현아 학습 코드 (손실 함수 파트)

결과(`results/hyeona/...`)를 만든 학습 스크립트. 읽고 비교하는 용도로 올렸다.

- `train_path_v6.py`: 학습·평가. 사용 예는 파일 맨 위 설명 참고 (철민 님 설정 재현 옵션 포함).
- `dataset_path.py`: 데이터 로더. 서버 경로는 넣지 않았다. 환경변수 `PATHMNIST_ROOT`, `PATHMNIST_CACHE` 로 지정한다.
- `model.py`: ImageNet1K_V1 사전학습 ResNet-18, 마지막 층은 일반 `nn.Linear`.
- `losses.py`: CE / CB / Focal / CB×Focal. Weighted CE는 `train_path_v6.py` 안에서 만든다.

## 분석 스크립트 (재학습 없음, 저장된 logit만 읽음)
GPU는 필요 없지만 master 노드에서 돌리지 않고 `srun`/`sbatch`로 받은 노드에서 돌린다.

- `eval_sigma_sweep.py`, `sigma_sweep.sbatch`: 평가 색 변화 강도(HED sigma)를 바꿔 학습이 끝난 run을 다시 잰다.
- `threshold_sweep.py`: TUM 점수에 더하는 값 b를 바꿔 recall·precision 변화를 본다 (탐색 분석).
- `tum_ap_paired.py`: 판정 기준과 무관한 TUM AP와 시드별 짝지은 차이, 놓친 TUM이 간 클래스를 센다.
- `view_tum_as_norm.py`, `view_tum_as_norm.sbatch`: 정답이 TUM인데 NORM으로 예측된 사진을 직접 보는 그림을 만든다.

위 스크립트가 만든 표는 `reports/hyeona/stain_jitter_20261107/analysis/`에 있다. 실행 당시 코드 버전과의 일치는 확인하지 못했다(그 폴더의 README 참고).
