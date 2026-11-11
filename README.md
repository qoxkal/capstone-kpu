# 캡스톤: 희소 클래스(TUM) 성능 개선 실험

대시보드: 저장소 Settings → Pages에 표시된 주소 (push하면 자동 갱신, 1~2분 걸림)

## 구조
- `code/`    학습·평가 코드, `save_run.py`(결과 저장 공통 함수), `code/v2/`(baseline v2 공통 학습·평가)
- `configs/` v2 프로토콜(P2, P2-cos)·데이터·실험 그리드·비교 명세
- `data_manifests/` v2 데이터 목록(이미지 번호·픽셀 해시·부분집합·val 역할). 이미지 자체는 서버에만
- `docs/`    v2 설계·데이터·결과 형식·실행 순서·검증 기록
- `scripts/seraph/` 계산 노드용 데이터 준비·학습 job 템플릿
- `results/` 작성자별 폴더에 run마다 `run.json` (작은 파일만), 팀원 상태 메모 `status.json`
- `tools/`   `collect.py`(합치기), `validate.py`(형식 검사), `build_dashboard.py`와 `dash_template.html`(대시보드), `import_csv.py`(CSV 변환)
- `.github/workflows/` `dashboard.yml` push하면 검사 후 대시보드를 만들어 GitHub Pages에 올림, `validate.yml` 브랜치·PR 검사
- `AGENTS.md`, `CLAUDE.md` AI 도구와 팀원용 규칙, `.github/pull_request_template.md` PR 체크리스트

## baseline v2 (공통 프로토콜, 2026-10-29 추가)
개인별 학습 코드(`code/hyeona/`, `code/bomin/`)와 기존 결과(legacy)는 그대로 두고, 공통 경로를 `code/v2/`에 새로 둔다.
설계는 `docs/BASELINE_V2.md`, 실행 순서는 `docs/RUNBOOK_V2.md`.

    전달본 풀(pathmnist224_TUM_seed11) → data_manifests/ (subset r011·r101–r105, val 역할)
      → code/v2/train.py (P2, 4,200 update, train+val만)  → results/<owner>/<method>/<run_id>/run.json (status=trained)
      → tools/select_v2.py (val_select만으로 k*·최종 후보 잠금)
      → code/v2/evaluate.py (잠금 확인 후 test 평가, status=evaluated)
      → tools/stats_v2.py (J1–J4 비교 명세대로 짝지어 판정) → tools/collect.py → 대시보드 "baseline v2" 탭

| 상태 | 근거 |
|---|---|
| 코드 구현 | `code/v2`, `tools/*_v2.py`, 합성 자료·CPU 테스트 (`docs/VALIDATION_V2.md`) |
| 데이터 준비 | 전달본 tar·픽셀 검사는 한 PC에서 통과. **각 서버 사본은 `scripts/seraph/prep_data_v2.sh`로 따로 확인** |
| GPU 학습·평가 | 진행 중. P2-cos로 TUM 50장과 희소 클래스 돌리기(9개 클래스) 학습·평가 결과가 `results/`에 올라오는 중. 경과는 `docs/experiments/rare_rotation_20261111/README.md` |

legacy 결과(schema 1)는 대시보드 기존 탭에 그대로 보이고, v2 결과와 섞어서 짝짓지 않는다.

## 희소 클래스 돌리기 (2026-11-10 시작)
TUM 하나만 희소하게 만들면 결론이 TUM에만 맞을 수 있어서, 9개 클래스를 하나씩 50장으로 줄여 같은 학습·평가를 반복하고 희소 클래스 recall의 9개 평균으로 방법을 비교한다.
설계와 제출 방법은 `code/bomin/rare_rotation/README.md`, 방법별 진행·결과·미결 사항은 `docs/experiments/rare_rotation_20261111/README.md`, Balanced Softmax 설명은 `docs/BALANCED_SOFTMAX_V2.md`.
이 조건의 run에서 `tum_*` 열은 항상 TUM 클래스 값이다. 희소 클래스 성능은 `rare_recall` 등 `rare_*` 열과 `summarize.py` 표의 "희소 recall"로 본다.

## 결과 올리는 방법
1. 학습 끝에 `save_run(...)` 호출 (`code/save_run.py` 맨 위 사용 예 참고). v2는 `code/v2/train.py`·`evaluate.py`가 직접 저장한다.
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
| 방법 `method` | `ce`, `wce`(Weighted CE), `cb`, `focal`, `cbfocal`, `ldam_drw`, `arce`, `pcgrad`, `augment`, v2 추가: `ce_drw`, `balanced_softmax` (v2(schema 2)는 `ce`, `wce`, `cb`, `ce_drw`, `ldam_drw`, `arce`, `balanced_softmax`만) |
| v2 처리 | method(손실)와 별개로 `sample_source`(orig/gen)·`exposure`(1,2,4,10,20)·`mixup`으로 A/B/C/D를 표시 |
| v2 부분집합 | `r011`(전달본 순서), `r101`–`r105`. `balanced_1000`은 `pool1000` 공통 참조선 한 벌 |
| 조건 `cond` | `tum_0010`, `tum_0050`, `tum_0100`, `tum_0200`, `tum_0500`, 기준선은 `balanced_1000` (TUM 1,000장). v2 희소 클래스 돌리기: `adi_0050`, `back_0050`, `deb_0050`, `lym_0050`, `muc_0050`, `mus_0050`, `norm_0050`, `str_0050` (그 클래스만 50장, exposure 1·orig만) |
| v2 프로토콜 `protocol_id` | `P2`, `P2-cos`, `P2-cos-sj-light`, `P2-cos-sj-strong`, `P2-sj-strong` (값을 바꾸면 새 id) |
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

## 테스트
    python -m pip install -r requirements-test.txt     # torch 부분은 파일 안의 CPU wheel 명령
    cd tests && python -m unittest discover -v
