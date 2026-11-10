# stain jitter 추가 분석 표 (현아)

`../../README.md`(팀 공유 메모)가 근거로 든 분석 출력 CSV다. 학습 결과 등록(`results/`)이 아니라 스키마 밖의 분석 표이며, **검증 자료에서의 결과**다. 값은 서버·로컬에서 나온 파일을 그대로 복사했고 고치지 않았다.

| 파일 | 내용 | 만든 코드 |
|---|---|---|
| `ensemble.csv` | 8개 그룹의 앙상블 vs 개별 모델 평균 (3개 평가) | `code/bomin/ext_val/ensemble_eval.py` (실행 당시 버전은 확인 필요) |
| `per_run_sigma.csv` | 모델 30개 × 색 변화 강도(sigma)별 평가 | `code/hyeona/eval_sigma_sweep.py` (실행 당시 버전은 확인 필요) |
| `threshold_p98/` | TUM 판정 기준 b 탐색, **보고용**(precision 하한 추가). `selected.csv`, `sweep_curve.csv` | `code/hyeona/threshold_sweep.py` |
| `threshold_first_search/` | 같은 탐색의 **첫 실행**(precision 하한 없음). 탐색 이력이며 보고용이 아님 | 같음 |
| `ap/` | 쌍별 TUM AP 차이, 앙상블 AP, 놓친 TUM의 오분류 클래스, run별 AP | `code/hyeona/tum_ap_paired.py` |
| `tum_norm/tum_norm_images.csv` | 꾸준히 TUM을 NORM으로 보는 사진 목록(사진 id만, 이미지 없음) | `code/hyeona/view_tum_as_norm.py` |

- 판정 기준 b 탐색은 결과를 본 뒤 규칙을 보완한 탐색 분석이다. 사전에 확정한 독립 검증 결과가 아니다.
- 로그, 체크포인트, 원본 예측(npz), 사진 PNG는 올리지 않았다.
- 각 CSV를 만든 실행의 코드 버전과 현재 코드가 같다는 근거는 확인하지 못했다.
