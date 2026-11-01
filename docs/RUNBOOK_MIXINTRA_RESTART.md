# TUM 내부 Mixup 재시작: 생성 한 건과 smoke 한 건

## 범위와 기준

기준 커밋: aa13462e16202ca48cb0d4e64e74f3bf96927925.
이 문서는 기존 baseline v2 위에 추가하는 탐색 실험의 실행서다.
LLM_DEVELOPMENT_REQUEST.md의 전체 baseline 재구축 지시를 실행하지 않는다.
요청서 3.1의 온라인 D Mixup은 그대로 둔다. 이번 요청으로 추가하는 것은
학습용 TUM 50장 안에서만 만든 오프라인 혼합 이미지이며 C 입력 경로로 학습한다.

새 파일만 추가한다. 공통 학습기, protocol, 비교 registry, 데이터 manifest,
기존 결과, 기존 workflow는 변경하지 않는다. 추가 workflow는 합성 테스트만 실행하며
서버 접속, GPU 작업, Pages 배포를 하지 않는다. 기존 결과 재학습은 필요 없다.

## 실험 의미

- subset=r101, cond=tum_0050, loss=ce, 학습 중 추가 Mixup은 off.
- 기본 2장 혼합. 3장과 4장도 생성기와 합성 테스트에서 지원한다.
- 각 원본을 scheduling anchor로 삼아 slot 1..19를 만든다. slot 0은 원본이다.
- 혼합에 사용하는 다른 부모는 같은 50장 중에서 중복 없이 고른다.
- 대칭 Dirichlet(alpha=1)의 가중치를 사용한다. 2장에서는 Beta(1,1)과 같다.
- 최대 부모 가중치 0.8, 슬롯당 시도 상한 100. 초과하면 전체 생성은 실패한다.
- RGB uint8 원본의 float64 가중합을 rint로 반올림해 PNG로 저장한다.
- 생성 한 건은 950개를 만들고, x2/x4/x10/x20은 앞 slot을 사용한다.
- 첫 smoke는 x2: 원본 TUM 50 + 생성 50 = TUM 100개 항목이다.
- plan의 비TUM 8,000개와 기존 P2 설정은 유지한다.
- 원본과 같은 픽셀이나 이미 생성한 이미지와 중복되는 픽셀은 거부한다.
- qc_auto=pass는 파일/수학/중복 검사를 뜻한다. 병리학적 타당성은 보장하지 않는다.
- 사람 QC는 not_reviewed다. 생성 후 사용자가 이미지를 직접 살펴본다.

기존 C schema는 부모 하나만 scheduling anchor로 받는다. 실제 모든 부모 ID,
부모 픽셀 해시, 가중치는 params_json에 기록하고 새 검증기가 이를 재계산한다.
기존 공통 validate_generated만으로 이 추가 계약을 검증했다고 간주하지 않는다.
smoke_mixintra.py를 통해 실행해야 한다.

contributions.json은 각 exposure의 생성 이미지 가중치 합이며 원본 slot0을 제외한다.
학습 trace의 원본 노출은 anchor 기준이다. 실제 혼합 픽셀의 학습 기여량이나
고유 원본 수가 증가했다는 증거로 해석하지 않는다. B/C의 항목 계획과
augmentation stream은 같지만, C의 실제 다중 부모 기여량까지 같다는 뜻은 아니다.

## 저장 위치

기본 PRIVATE=/data/$USER/mixintra_explore이며 저장소 밖이어야 한다.

- bundles/<GEN_VERSION>/r101/: images/, generated.csv, binding_tum_0050.json,
  contributions.json, rejections.json
- smoke/<JOB_ID>/: 기존 학습기의 smoke checkpoint와 smoke_summary.json
- results/: 격리된 결과 경로. 이번 smoke는 run.json을 쓰지 않는다.

생성 이미지는 공유 /data에 보관해 노드가 달라도 접근한다. 원본과 학습 캐시는
배정된 노드의 /local_datasets/$USER 아래에 준비한다. 공용 results/에는 쓰지 않는다.
완성 bundle은 덮어쓰지 않는다. 같은 버전을 다시 제출하면 실패하는 것이 정상이다.
기존 bundle을 삭제해 같은 이름을 재사용하지 말고 설정이 바뀌면 새 버전을 쓴다.

## 1. 내 컴퓨터: 별도 브랜치에 패치 적용

PowerShell에서 실행한다. 명령이 실패하면 다음 명령을 실행하지 않는다.
패키지에 포함된 Apply-Mixintra.ps1은 Git 상태와 기준 파일 해시를 먼저 검사한다.
기존 변경을 삭제하거나 stash하지 않는다. 적용까지만 하며 commit/push하지 않는다.

```powershell
& '패키지를 푼 폴더\Apply-Mixintra.ps1' -Repo "$HOME\capstone-kpu-main"
```

브랜치: cheolmin/mixintra-restart-20261031. 기준 커밋에서 작성했으므로
main이 이후 변경됐다면 PR 전 최신 main과의 호환성을 별도로 검토한다.
기존 mixintra 브랜치는 삭제하거나 덮어쓰지 않는다.

```powershell
Set-Location "$HOME\capstone-kpu-main"
git status --short --branch
git diff --stat
git ls-files --others --exclude-standard
```

새 파일은 추적 전이므로 git diff --stat에 나타나지 않을 수 있다.
로컬 Python이 준비됐다면 아래를 실행한다. 서버 master에서는 실행하지 않는다.

```powershell
py -3.13 tools/validate.py results
```

검사 통과 후 파일을 지정해 stage하고 내용을 검토한다.

```powershell
git add tools/gen_mixup_intra.py tools/smoke_mixintra.py scripts/seraph/mixintra_env.sh scripts/seraph/gen_mixintra.sbatch scripts/seraph/smoke_mixintra.sbatch tests/test_gen_mixup_intra.py docs/RUNBOOK_MIXINTRA_RESTART.md .github/workflows/mixintra-tests.yml
git diff --cached --stat
git diff --cached --check
git commit -m "TUM 내부 Mixup 생성기와 격리된 smoke 실행 추가"
git push -u origin cheolmin/mixintra-restart-20261031
```

push 대상은 실험 브랜치다. main merge는 하지 않는다. PR은 팀원 검토 후 진행한다.
새 workflow의 CPU 통합 테스트 결과도 확인한다. CI 실패를 무시하고 본 학습으로 확대하지 않는다.

## 2. 서버 master: 브랜치와 제출 준비

```bash
cd "/data/$USER/capstone-kpu-main"
git status --short --branch
git fetch origin
git switch --track origin/cheolmin/mixintra-restart-20261031
git log -1 --oneline
mkdir -p logs
bash -n scripts/seraph/mixintra_env.sh
bash -n scripts/seraph/gen_mixintra.sbatch
bash -n scripts/seraph/smoke_mixintra.sbatch
```

기존 로그와 requirements-lock.txt는 삭제하거나 커밋하지 않는다.
코드/config/tools/scripts에 미커밋 변경이 있으면 job은 중단한다.
git 전환이 파일 충돌로 실패하면 강제로 덮어쓰지 않는다.

```bash
export PY="/data/$USER/venvs/capstone/bin/python"
export OWNER=cheolmin
export GEN_VERSION=mixintra2_v2
export N_MIX=2
export GEN_SEED=20261030
```

mixintra2_v2는 제안 이름이다. 팀 합의 이름이 있으면 GEN_VERSION만 바꾸되
이미 사용한 버전의 내용을 바꾸지 않는다. 생성 시드와 학습 시드는 별개다.
PY는 계산 노드에서 export했던 값이 master에 남아 있다고 가정하지 않는다.

## 3. 생성 한 건 제출

```bash
sbatch --account=ugrad_ce --partition=debug_ce_ugrad --qos=ugrad --time=01:00:00 scripts/seraph/gen_mixintra.sbatch
squeue -u "$USER"
```

반환된 숫자 job ID로 아래 GEN_JOB을 바꾼다.

```bash
tail -n 40 logs/mixintra_gen_GEN_JOB.out
sacct -j GEN_JOB --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

완료 조건: GENERATION PASS: 950 images, Slurm COMPLETED, ExitCode=0:0.
가중치 제한으로 rejected attempts가 0보다 커도 오류가 아니다.
최대 시도 초과, 픽셀 불일치, 부모 범위 위반은 중단 사유다.
생성 이미지는 scp로 일부 받아 원본 대비 과도한 흐림이나 이상을 직접 살펴본다.
자동 QC를 사람 QC로 바꿔 적지 않는다.

## 4. smoke 한 건 제출

생성이 성공한 다음에만 실행한다. 같은 GEN_VERSION을 사용한다.

```bash
export EXPOSURE=2
export SEED=11
sbatch --account=ugrad_ce --partition=debug_ce_ugrad --qos=ugrad --time=02:00:00 scripts/seraph/smoke_mixintra.sbatch
squeue -u "$USER"
```

새 job ID로 SMOKE_JOB을 바꾼다.

```bash
tail -n 60 logs/mixintra_smoke_SMOKE_JOB.out
sacct -j SMOKE_JOB --format=JobID,State,ExitCode,Elapsed,MaxRSS
```

완료 조건:

1. BUNDLE VERIFY PASS
2. 공통 학습기에서 140 updates, attempted=140, skipped=0
3. MIXINTRA SMOKE PASS
4. Slurm COMPLETED와 ExitCode=0:0

기존 학습기는 일부 smoke 실패에서도 종료 코드 0을 반환할 수 있다.
새 실행기는 반환된 실제 update 수와 skip 수를 확인하므로 성공 문자열만 추측하지 않는다.
OOM이면 batch size를 임의로 낮추지 말고 로그와 GPU 모델을 확인한다.
AMP skip이 나면 dtype이나 P2 설정을 임의로 바꾸지 않는다.
각 smoke는 job ID별 별도 산출물 폴더를 사용하므로 재점검을 위해 기존 checkpoint를 지울 필요가 없다.
대기/실행 중에는 저장소의 코드와 설정을 바꾸지 않는다.

## 5. 이번 단계 이후

생성 한 건과 smoke 한 건이 통과한 후 본 학습 한 건을 준비한다.
이번 smoke 전용 스크립트는 SMOKE_UPDATES=0을 넘겨도 본 학습으로 전환되지 않는다.
본 학습은 별도의 명시적 실행기로 준비하고 결과는 계속 공용 results/와 분리한다.
현재 selection/statistics 코드의 gen_version 미구분은 이 패치에서 수정하지 않았다.
따라서 생성본 manifest나 결과를 공용 분석 입력에 복사하지 않는다.
공통 비교 도구 변경과 test 평가 잠금은 팀 검토가 필요한 별도 작업이다.

## 검증 명령

로컬 환경 또는 사람이 배정받은 계산 노드에서만 실행한다.

```bash
"$PY" -m unittest discover -s tests -p test_gen_mixup_intra.py -v
```

합성 데이터 생성, 다중 부모 검증, prefix 재현성, 픽셀 변조 거부,
부모 변조 거부, 누락 slot 거부, 덮어쓰기 방지, 재시도 상한,
공통 plan/loader 호환, smoke 실패 감지를 검사한다.
torch가 있으면 tiny 모델로 B/C CPU 통합 smoke도 실행한다.
전체 회귀 테스트는 tests/에서 python -m unittest discover -v로 실행한다.
