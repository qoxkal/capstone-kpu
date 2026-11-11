# 이 저장소에서 작업하는 AI 도구(와 사람)를 위한 규칙

캡스톤디자인: PathMNIST(224)에서 희소 클래스 TUM 성능 개선 실험을 팀원 3명(hyeona, cheolmin, bomin)이 나눠서 하고,
결과를 이 저장소에 모아 대시보드(GitHub Pages)로 본다. 코드를 바꾸거나 push하기 전에 이 파일을 먼저 읽을 것.

> 이 파일은 AI 도구에게 주는 **안내**이지 보안 장치가 아니다. 도구가 놓칠 수 있으니 push 전에 사람이 `git status`와 `git diff --stat`을 직접 본다.
> 강제로 막는 것은 `tools/validate.py`(Actions)와 `.gitignore`뿐이다.

## 0. 먼저 지킬 것: Seraph 클러스터 (위반하면 job 강제 종료, 한 학기 사용 정지)
- **Seraph 서버(특히 master 노드 moana)에서 Claude Code 같은 AI 에이전트를 실행하지 않는다.** AI 도구는 내 컴퓨터에서만 쓰고, 서버에는 결과 파일과 스크립트만 옮긴다.
- master 노드에서 Python 실행, 데이터셋 압축 해제·대용량 복사, `find`·`rg`·`grep -R` 같은 재귀 검색을 하지 않는다. 이런 작업은 `srun`/`sbatch`로 받은 GPU 노드에서만 한다.
- 크롤링·크래킹 금지. 질문은 Slack `ai-server` 워크스페이스의 `users` 채널에 올린다.
- 용량 큰 것(Anaconda, pip 캐시, 데이터, 체크포인트)은 `/data/<계정>/`에 둔다. `/home`은 거의 가득 차 있다.
- 사용자가 "서버에서 이 명령 실행해 줘"라고 하면 실행하지 말고, 어느 노드에서 어떻게 실행해야 하는지 설명만 한다.

## 1. 폴더
- `code/` 학습·평가 코드, `code/save_run.py`(결과 저장 공통 함수)
- `results/<작성자>/...` run마다 `run.json`, 또는 `results/<작성자>/csv/*.csv`, 묶음은 `results/imported/*.runs.json`
- `results/status.json` 각자 "한 것/돌리는 중/다음" 메모 (대시보드 맨 위 카드)
- `tools/` 합치기(`collect.py`), 검사(`validate.py`), 대시보드(`build_dashboard.py`, `dash_template.html`), CSV 변환(`import_csv.py`)
- baseline v2: `code/v2/`(공통 학습·평가), `configs/`(프로토콜·비교 명세), `data_manifests/`(데이터 목록), `docs/`(설계·실행 순서),
  `tools/{build_data_v2,check_data_v2,build_exposure_plan,select_v2,stats_v2}.py`, `scripts/seraph/`(job 템플릿), `results/analysis/`(선택 잠금·통계)

## 2. 이름 규칙 (대시보드가 같은 것끼리 묶는 기준)
| 항목 | 값 |
|---|---|
| 작성자 `owner` | `hyeona`, `cheolmin`, `bomin` (폴더 이름과 같아야 함) |
| 방법 `method` | `ce`, `wce`, `cb`, `focal`, `cbfocal`, `ldam_drw`, `arce`, `pcgrad`, `augment` / v2(schema 2)는 `ce`, `wce`, `cb`, `ce_drw`, `ldam_drw`, `arce`, `balanced_softmax` |
| 조건 `cond` | `tum_0010`, `tum_0050`, `tum_0100`, `tum_0200`, `tum_0500`, 기준선 `balanced_1000` / 희소 클래스 돌리기(v2만): `adi_0050`, `back_0050`, `deb_0050`, `lym_0050`, `muc_0050`, `mus_0050`, `norm_0050`, `str_0050` (그 클래스만 50장, TUM은 `tum_0050`, exposure 1·orig만) |
| 시드 | 가능하면 11, 22, 33, 44, 55 |
| `ckpt_rule` | `best_val_macro_f1` |
| 같은 방법의 다른 설정 | `variant`로 구분하고 값은 `loss_params`에 기록 |
| 증강 실험(A 기본 / B 원본 반복 / C 생성본) | `method`는 손실(`ce`, `cb`) 그대로, `variant`는 `repeat_m3`, `diffusemix_m3`(m은 원본 1장당 추가 횟수), n_c를 센 장수로 쓰면 `_cnt-pool`. A는 `variant` 없음 |

새 방법 이름이나 값을 만들 때는 임의로 정하지 말고 사용자에게 물어본다(`tools/collect.py`의 `NAMES`, `method_label`도 함께 고쳐야 한다).

### 2.1 baseline v2 식별자 (docs/RESULT_SCHEMA_V2.md)
위 표의 증강 `variant`(`repeat_m3`, `diffusemix_m3`, `_cnt-pool`)는 schema 1(legacy) 결과용이다. schema 2(v2) run은 variant 대신
아래 `sample_source`·`exposure`로 같은 내용을 기록한다 (예: B ×4 = `orig`, exposure 4 / C ×4 = `gen`, exposure 4).

| 항목 | 값 |
|---|---|
| `sample_source` | `orig`(원본 반복) / `gen`(생성본). A/B/C/D는 method를 덮어쓰지 않고 `sample_source`·`exposure`·`mixup`에서 표시 |
| `exposure` | 1, 2, 4, 10, 20 (TUM 항목 수 = k × 원본 수) |
| `subset_id` | `r011`(전달본 순서), `r101`–`r105`. `balanced_1000`은 `pool1000`(공통 참조선 한 벌) |
| `protocol_id` | `P2`, `P2-cos`, stain jitter를 더한 `P2-cos-sj-light`(sigma 0.05), `P2-cos-sj-strong`(sigma 0.10), 선형 분류층용 `P2-sj-strong`(sigma 0.10). 값을 바꾸면 새 id를 만든다. 테스트 전용은 `FIXTURE-...`(results/에 쓰지 않음) |
| 예산 | `total_updates`=4200 (schema 2는 epochs를 쓰지 않음) |
| 결과 식별 | `run_uid`(학습 정체성 해시), `experiment_key`(코드 상태 제외). 같은 experiment_key의 다른 run은 audit replicate |

## 3. 결과를 저장하는 법
- 학습 끝에서 `save_run(...)`을 한 번 호출한다 (사용 예는 `code/save_run.py` 맨 위). 지표는 점수(logit)에서 이 함수가 계산한다. **직접 계산해서 넣지 않는다.**
- config 필수 항목: `opt, lr, wd, sched, aug, batch_size, epochs(또는 total_updates), ckpt_rule`. 값을 추측해서 채우지 말고 실제로 쓴 값을 넣는다.
- 지표는 0~1 값이다 (퍼센트 아님).
- `save_run`은 혼동행렬(`viz.json`)을 항상 같이 저장한다. 대시보드의 t-SNE 그림을 원하면 `features=테스트 이미지의 마지막 층 직전 특징(N x 512)`을 넘긴다. t-SNE 계산은 run당 수십 초~몇 분이 걸리므로 **GPU 노드의 job 안에서 학습 직후 한 번만** 계산하고 master 노드에서는 하지 않는다. `viz.json`은 run당 약 100KB라 올려도 된다.
- 이미 만든 특징 파일(`test_logit`, `test_feat`, `y_test`가 든 npz)에서 나중에 만들려면 `tools/make_viz.py`.
- 이미 CSV(`train_path_v5/v6` 형식)가 있으면 `results/<작성자>/csv/` 에 그대로 넣는다. 열이 다르면 `tools/validate.py`가 알려 준다.
- 기준 설정(`tools/collect.py`의 `REFERENCE`)과 다르게 돌린 run은 대시보드에서 칩으로 표시된다. 의도한 변경이면 그대로 두고, 실수로 다른 것이면 다시 돌린다.
- **결과 숫자를 지어내거나 어림해서 넣지 않는다.** 없는 값은 비워 두고 사용자에게 알린다.
- v2: 학습은 `code/v2/train.py`(status=trained, test 미접근), test는 `code/v2/evaluate.py`(선택 잠금 확인 후)만 쓴다.
  test 지표를 직접 계산해 레코드에 넣지 않는다. 비공개 산출물(checkpoint·logits·특징·노출 기록)은 서버 `--artifacts-root`에만 둔다.
- 실제 해시·서버 경로·GPU 측정값·사람의 QC 판정을 만들어 넣지 않는다. 확인하지 않은 값은 null과 이유로 남긴다.
- 생성본 manifest의 `qc_human_*`는 사람이 실제로 본 결과만 적는다 (기본 `not_reviewed`).

## 4. push 전에 (순서대로)
1. `git status`로 올라갈 파일을 확인한다. **`git add .` / `git add -A` 대신 경로를 지정**한다 (`git add results/<내 이름>`).
2. 올리면 안 되는 것: 데이터셋, 체크포인트(`*.pt`), 점수 파일(`*.npz`), 토큰·비밀번호, 서버 계정 정보.
3. `python3 tools/validate.py results` 가 "검사 통과"인지 확인한다.
4. 대시보드 확인(선택): `python3 tools/collect.py results runs.json && python3 tools/build_dashboard.py runs.json site/index.html results`
5. 커밋 메시지는 한국어로 무엇을 추가했는지 쓴다.

## 5. 공통 코드를 바꿀 때
- `code/`의 공통 부분(데이터 로더, 평가, `save_run.py`)과 `tools/collect.py`의 `REFERENCE`는 모든 결과의 의미를 바꾼다. **`main`에 바로 올리지 말고 브랜치에서 수정하고 Pull Request로 올려 팀원 1명 이상이 확인한 뒤 합친다.**
- 바꿨다면 PR 설명에 "기존 결과를 다시 돌려야 하는지"를 적는다.
- `code/save_run.py`의 함수 인자와 `run.json` 형식(`schema`)은 임의로 바꾸지 않는다. 바꿀 때는 `tools/validate.py`, `tools/collect.py`도 함께 맞춘다.
- `configs/protocol_p2*.json`, `configs/comparisons_v2.json`, `data_manifests/**/tum_order.json`, `data_manifests/**/rare_orders/*.json`은 동결 대상이다.
  커밋된 `tum_order.json`은 numpy 버전이 바뀌어도 다시 쓰지 않는다 (`tools/build_data_v2.py build --verify-existing`으로 비교만).
- 테스트: `cd tests && python -m unittest discover -v`. 기존 `tests/test_splits.py`는 지우거나 대체하지 않는다.

## 6. 대시보드는 공개된다
저장소는 비공개지만 GitHub Pages 대시보드는 주소를 아는 사람 누구나 볼 수 있다. 결과 숫자와 설정만 올리고, 개인정보·학번·서버 주소·계정은 파일에 넣지 않는다.
