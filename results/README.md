# results/ 규칙

- run 하나당 `results/<작성자>/<방법>/<run_id>/run.json` (`code/save_run.py`의 `save_run()`이 만든다)
- 또는 `results/<작성자>/csv/*.csv` (train_path_v5/v6 형식 CSV를 그대로)
- 또는 `results/imported/*.runs.json` (여러 run 묶음)
점수 파일(`logits.npz`)은 `.gitignore`로 제외되므로 따로 보관한다(공용 드라이브 등).

필수 설정 항목: opt, lr, wd, sched, aug, batch_size, ckpt_rule, epochs(또는 total_updates)
기준 설정(tools/collect.py의 REFERENCE)과 다른 항목은 대시보드에 칩으로 표시되고, 같은 설정끼리만 비교된다.
형식 검사: `python3 tools/validate.py results`

## baseline v2 (schema 2)

형식은 `docs/RESULT_SCHEMA_V2.md`. 위 legacy(schema 1) 결과는 그대로 두고, 소급해서 고치지 않는다.

- `results/<owner>/<method>/<run_id>/run.json` : `code/v2/train.py`가 `status=trained`로 만들고, `code/v2/evaluate.py`가
  test assessment를 더하며 `status=evaluated`로 바꾼다. `invalid_amp_skip`, `failed` run도 지우지 않고 남긴다(평균에서 제외).
- 같은 폴더의 `<checkpoint>_<postprocess>.viz.json` : 혼동행렬(+ 선택적 t-SNE).
- `results/analysis/selection_lock_*.json` : `tools/select_v2.py`의 선택 잠금. 한 번 쓰면 바꾸지 않는다.
- `results/analysis/<registry_id>.{json,md}` : `tools/stats_v2.py`의 판정.

공개(GitHub·대시보드)하지 않는 것: checkpoint(`best.pt`, `last.pt`, `state.pt`), logits·특징 npz, 노출 기록
(`exposure_trace.json`), 학습 로그. 이것들은 서버 `--artifacts-root/<run_id>/`에 두고, run.json에는 이름과 SHA256만 적는다.

중복: 같은 run_uid가 같은 내용으로 두 곳에 있으면 하나로 합친다. 내용이 다르면 `tools/collect.py`가 두 경로를 알려 주고
실패한다. 코드 상태만 다른 재실행(같은 experiment_key)은 audit replicate로 표시되고 독립 반복으로 세지 않는다.
