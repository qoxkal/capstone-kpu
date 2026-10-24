# 캡스톤: 희소 클래스(TUM) 성능 개선 실험

대시보드: 저장소 Settings → Pages에 표시된 주소 (push하면 자동 갱신, 1~2분 걸림)

## 구조
- `code/`    학습·평가 코드, `save_run.py`(결과 저장 공통 함수)
- `results/` 작성자별 폴더에 run마다 `run.json` (작은 파일만), 팀원 상태 메모 `status.json`
- `tools/`   `collect.py`(합치기), `build_dashboard.py`와 `dash_template.html`(대시보드), `import_csv.py`(CSV 변환)
- `.github/workflows/dashboard.yml` push하면 대시보드를 자동으로 만들어 GitHub Pages에 올린다

## 결과 올리는 방법
1. 학습 끝에 `save_run(...)` 호출 (`code/save_run.py` 맨 위 사용 예 참고)
2. 서버에서 만들어진 `results/<내 이름>/` 를 내 컴퓨터로 내려받는다 (scp)
3. `git add results && git commit && git push`
4. 1~2분 뒤 대시보드가 갱신된다

이미 CSV로 가진 결과는 `tools/import_csv.py`로 묶음 파일(`*.runs.json`) 하나로 바꿔서 `results/` 에 올리면 된다.

## 이름 규칙 (대시보드가 같은 것끼리 묶는 기준)
| 항목 | 값 |
|---|---|
| 작성자 `owner` | `hyeona`, `cheolmin`, `bomin` |
| 방법 `method` | `ce`, `wce`(Weighted CE), `cb`, `focal`, `cbfocal`, `ldam_drw`, `arce`, `pcgrad`, `augment` |
| 조건 `cond` | `tum_0050`, `tum_0100`, `tum_0200`, `tum_0500`, 기준선은 `balanced_1000` (TUM 1,000장) |
| 시드 `seed` | 숫자. 가능하면 11, 22, 33, 44, 55 (더 쓰면 66, 77, ...) |
| 체크포인트 `ckpt_rule` | `best_val_macro_f1` (검증 최고 macro-F1 시점) |
| 같은 방법의 다른 설정 | `variant` (예: `b0.999`) 로 구분, `loss_params`에 값 기록 |

기준 설정(`tools/collect.py`의 `REFERENCE`)은 AdamW, lr 3e-4, wd 1e-4, cosine warmup, flip+rot90 증강, batch 64, 검증 최고 체크포인트다. 이와 다른 run은 대시보드에 칩으로 표시되고 같은 설정끼리만 비교된다.

## 상태 메모
`results/status.json`에 각자 "돌린 것 / 돌리는 중 / 다음"을 적으면 대시보드 맨 위 카드에 나타난다.

## 올리지 않는 것
점수 파일(`*.npz`), 체크포인트, 데이터셋, 서버 비밀번호·토큰. (`.gitignore` 참고)

## 내 컴퓨터에서 대시보드 확인
    python3 tools/collect.py results runs.json
    python3 tools/build_dashboard.py runs.json site/index.html
