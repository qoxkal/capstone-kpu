# TUM 내부 Mixup 본 학습 한 건

## 실행 범위

생성 job 152065와 smoke job 152066의 사용자 제공 로그에서 성공을 확인했다.
이번 추가는 본 학습 한 건을 위한 실행기다. 전체 실험이나 test 평가를 자동 실행하지 않는다.

고정한 첫 조건:
- owner=cheolmin, r101/tum_0050, CE, gen_version=mixintra2_v2
- exposure=2, seed=11, P2, 4200 successful updates
- 원본 TUM 50장 + 생성 50장, 비TUM 8000장
- online Mixup off, 새로운 모델 초기화부터 시작

smoke의 checkpoint를 이어 쓰지 않는다. 생성한 bundle은 그대로 재사용한다.
공통 code/v2, protocol, manifest, 비교 registry, 기존 results는 수정하지 않는다.
학습기에서 나온 읽기 전용 NumPy 배열 경고도 이번 패치에서 수정하지 않는다.

## 1. 내 컴퓨터 PowerShell: 패치 적용

실행 정책을 바꾸거나 ps1 스크립트를 실행할 필요가 없다.
본 학습 패키지의 fulltrain.patch 경로를 $patch에 지정한다.

```powershell
Set-Location "$HOME\capstone-kpu-main"
git status --short --branch
$patch = '본학습 패키지 폴더\fulltrain.patch'
git apply --check $patch
git apply $patch
git status --short --branch
```

첫 status에서 cheolmin/mixintra-restart-20261031 브랜치인지 확인한다.
기존 변경이 있거나 apply --check에서 오류가 나오면 이후 명령을 실행하지 않는다.
기존 파일을 덮어쓰거나 reset하지 않는다. 정상 변경은 새 파일 4개와 workflow 수정 1개다.

```powershell
py -3.13 tools/validate.py results
git add tools/train_mixintra.py
git add scripts/seraph/run_mixintra.sbatch
git add tests/test_train_mixintra.py
git add docs/RUNBOOK_MIXINTRA_FULL.md
git add .github/workflows/mixintra-tests.yml
git diff --cached --stat
git diff --cached --check
git commit -m "TUM 내부 Mixup 본 학습 실행과 결과 검증 추가"
git push origin cheolmin/mixintra-restart-20261031
```

검사 통과를 확인한 후 commit/push한다. main merge는 하지 않는다.
추가 workflow는 합성 테스트만 실행한다. CI 오류가 있으면 확인 후 진행한다.
패치에 포함된 테스트는 명령 아래처럼 실행할 수 있다. NumPy/Pillow 필요.

```bash
python -m unittest discover -s tests -p test_train_mixintra.py -v
```

## 2. 서버 master: 같은 브랜치 업데이트

각 명령을 한 줄씩 실행한다. 오류가 발생하면 중단한다.
master에서 Python 실행이나 패키지 설치는 하지 않는다.

```bash
cd "/data/$USER/capstone-kpu-main"
squeue -u "$USER"
git status --short --branch
git -c core.askPass= -c credential.helper= fetch origin
git merge --ff-only origin/cheolmin/mixintra-restart-20261031
git log -1 --oneline
mkdir -p logs
bash -n scripts/seraph/run_mixintra.sbatch
```

현재 브랜치가 cheolmin/mixintra-restart-20261031이고 실행/대기 중인 실험 job이 없어야 한다.
기존 logs/와 requirements-lock.txt는 삭제하거나 stage하지 않는다.
fetch에서 Username에는 본인 GitHub 계정, Password에는 PAT를 입력한다.
토큰을 명령행, 파일, 채팅에 넣지 않는다. 인증 도우미 경로 오류가 다시 나면
unset GIT_ASKPASS SSH_ASKPASS를 실행한 뒤 fetch를 재시도한다.
마지막 커밋 메시지는 'TUM 내부 Mixup 본 학습 실행과 결과 검증 추가'여야 한다.
main을 merge/pull하지 않는다. 최신 main과의 통합은 별도 PR 검토 대상이다.

## 3. 본 학습 한 건 제출

```bash
export PY="/data/$USER/venvs/capstone/bin/python"
export OWNER=cheolmin
export GEN_VERSION=mixintra2_v2
export EXPOSURE=2
export SEED=11
unset RESUME SMOKE_UPDATES
sbatch --account=ugrad_ce --partition=batch_ce_ugrad --qos=ugrad --time=06:00:00 scripts/seraph/run_mixintra.sbatch
squeue -u "$USER"
```

job 번호를 기록한다. 한 번만 제출한다. 6시간은 요청한 상한이며 소요 시간 예측이 아니다.
job이 대기/실행 중일 때 코드, 생성 bundle, protocol을 변경하지 않는다.
실행기는 140 update마다 validation을 수행하고 4200까지 학습한다.
실험별 lock으로 같은 조건의 동시 실행을 막는다.

## 4. 진행과 완료 확인

아래 JOB_ID를 실제 숫자로 바꾼다.

```bash
tail -n 60 logs/mixintra_train_JOB_ID.out
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

완료 기준:
- update 4200/4200
- 기존 학습기의 trained 출력
- 결과 validator의 검사 통과
- MIXINTRA FULL TRAIN PASS: 4200 updates, attempted=4200, skipped=0
- Slurm COMPLETED 및 ExitCode=0:0

로그에 trained만 있다고 최종 검증까지 통과한 것은 아니다.
학습기는 failed/invalid_amp_skip 결과를 남기고 반환할 수 있으나 wrapper는 비정상 종료 처리한다.
본 학습 결과는 status=trained이며 test 지표는 없다. validation 지표를 test 성능으로 보고하지 않는다.

## 5. 결과 위치와 실패 처리

기본 PRIVATE=/data/$USER/mixintra_explore 아래에 저장한다.

| 경로 | 내용 |
|---|---|
| results/cheolmin/ce/<run_id>/run.json | 본 학습 결과, validation 요약 |
| training/<run_id>/best.pt | validation 기준 best checkpoint |
| training/<run_id>/last.pt | 4200 update checkpoint |
| training/<run_id>/state.pt | 공통 학습기가 저장한 학습 상태 |
| training/<run_id>/exposure_trace.json | 노출 기록. 다중 부모의 실제 기여량과 구분 |
| training/<run_id>/train_log.jsonl | 학습 로그 |

새 커밋에서 학습하므로 smoke와 run_id가 달라질 수 있다.
공용 저장소 results/로 복사하거나 Git에 추가하지 않는다. 전체 패키지를 git add하지 않는다.
본 학습 wrapper는 --resume를 제공하지 않는다. 시간 초과/OOM/AMP skip 시 로그를 확인하고
동일 상태 재개가 적절한지 검토한 뒤 재개 경로를 별도로 준비한다.
코드를 바꾸거나 상태 파일을 지워서 자동 재실행하지 않는다.
강제 종료는 training/.locks 아래 lock을 남길 수 있다. 해당 job 종료 여부를 확인하기 전에는
lock을 삭제하지 않는다. 실패 레코드와 checkpoint는 보존한다.

이번 한 건의 학습/저장/검증 성공을 확인한 후에만 다른 시드와 exposure로 확대한다.
공통 선택/통계 도구의 gen_version 구분과 test 평가 잠금은 여전히 별도 팀 검토 사항이다.
