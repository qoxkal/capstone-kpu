# 캡스톤: 희소 클래스(TUM) 성능 개선 실험

대시보드: 저장소 Settings → Pages에 표시된 주소 (push하면 자동 갱신, 1~2분 걸림)

## 구조
- `code/`    학습·평가 코드, `save_run.py`(결과 저장 공통 함수)
- `results/` 작성자별 폴더에 run마다 `run.json` (작은 파일만), 팀원 상태 메모 `status.json`
- `tools/`   `collect.py`(합치기), `validate.py`(형식 검사), `build_dashboard.py`와 `dash_template.html`(대시보드), `import_csv.py`(CSV 변환)
- `.github/workflows/` `dashboard.yml` push하면 검사 후 대시보드를 만들어 GitHub Pages에 올림, `validate.yml` 브랜치·PR 검사
- `AGENTS.md`, `CLAUDE.md` AI 도구와 팀원용 규칙, `.github/pull_request_template.md` PR 체크리스트

## 결과 올리는 방법
1. 학습 끝에 `save_run(...)` 호출 (`code/save_run.py` 맨 위 사용 예 참고)
2. 서버에서 만들어진 `results/<내 이름>/` 를 내 컴퓨터로 내려받는다 (scp)
3. `git add results && git commit && git push`
4. 1~2분 뒤 대시보드가 갱신된다

이미 CSV(`train_path_v5/v6` 형식)로 가진 결과는 변환 없이 `results/<내 이름>/csv/` 에 그대로 넣고 push하면 된다. Actions가 알아서 읽는다.
(`tools/import_csv.py`는 CSV를 `*.runs.json` 묶음으로 미리 바꾸고 싶을 때만 쓴다.)

push하면 먼저 `tools/validate.py`가 형식을 검사하고, 어긋나면 Actions가 실패(빨간 X)하면서 이유를 알려 준다. 이때 대시보드는 이전 상태로 남는다.

## AI 도구를 쓸 때
`AGENTS.md`(Claude Code는 `CLAUDE.md`)에 규칙이 있다. 특히 **Seraph 서버에서 AI 에이전트를 실행하면 안 된다.** 이 파일은 안내일 뿐이고, 강제로 막는 건 `validate.py`와 `.gitignore`다.

## 혼동행렬과 t-SNE 그림
`save_run`이 run마다 혼동행렬을 `viz.json`으로 저장하고, `features=`를 넘기면 t-SNE 좌표도 저장한다. 대시보드의 "혼동행렬·분포" 탭에서 방법·TUM 장수·시드를 골라 본다.
이미 있는 특징 파일에서는 `python3 tools/make_viz.py --owner <이름> --out results/<이름>/viz feat/*.npz`.
t-SNE 좌표 파일을 보려면 대시보드를 서버로 열어야 한다(`cd site && python3 -m http.server`). GitHub Pages에서는 그냥 열린다.

## 이름 규칙 (대시보드가 같은 것끼리 묶는 기준)
| 항목 | 값 |
|---|---|
| 작성자 `owner` | `hyeona`, `cheolmin`, `bomin` |
| 방법 `method` | `ce`, `wce`(Weighted CE), `cb`, `focal`, `cbfocal`, `ldam_drw`, `arce`, `pcgrad`, `augment` |
| 조건 `cond` | `tum_0010`, `tum_0050`, `tum_0100`, `tum_0200`, `tum_0500`, 기준선은 `balanced_1000` (TUM 1,000장) |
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
    python3 tools/build_dashboard.py runs.json site/index.html results
