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

## per_run_sigma.csv 해석 (2026-11-12 추가)
`per_run_sigma.csv`(모델 30개 × σ 4개 = 120행)는 **val_select만** 쓴다(`eval_sigma_sweep.py` 머리말). 학습이 끝난 모델을 평가 색 변화 강도 σ만 바꿔 다시 잰 값이고 재학습은 없다. σ=0.20은 `val_select_cs`와 같은 변환이다. 아래는 이 CSV에서 직접 계산한 TUM recall 변화다(시드 5개 평균, σ=0 → σ=0.20).

| 방법 | 색 변형 없이 학습 | light(σ=0.05) | strong(σ=0.10) |
|---|---:|---:|---:|
| WCE | -4.45%p | -2.96%p | -1.35%p |
| CB | -4.56%p | -2.65%p | -1.07%p |

- 학습 때 색을 흔든 모델이 σ가 커질 때 덜 떨어진다. strong이 가장 덜 떨어졌고, 두 손실 모두 strong의 시드 5개 하락폭이 base의 시드 5개 하락폭보다 모두 작았다(예: CB strong 최대 -1.75%p, base 최소 -3.96%p).
- σ=0(원래 색)에서는 strong의 TUM recall이 base보다 약간 낮다(WCE -0.44%p, CB -0.56%p, `../README.md`의 표와 같은 값).
- `ensemble.csv`: 시드 5개 그룹 6개 × 평가 3종 모두에서 앙상블 TUM recall이 개별 모델 평균보다 높았다(+0.58 ~ +2.53%p).
- 한계: r101 하나, 시드 5개, WCE·CB만 봤고 유의성 검정은 하지 않았다. 이 CSV는 val_select 기준이라 ext_val(공식 test 일부)에서 stain jitter가 base를 넘지 못했다는 `../README.md`의 결과와 함께 읽어야 하며, "색 변화에 강해진다"를 모든 자료·지표로 일반화하지 않는다. 최종 test 결과가 아니다.
