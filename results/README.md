# results/ 규칙

- run 하나당 `results/<작성자>/<방법>/<run_id>/run.json` (`code/save_run.py`의 `save_run()`이 만든다)
- 또는 `results/<작성자>/csv/*.csv` (train_path_v5/v6 형식 CSV를 그대로)
- 또는 `results/imported/*.runs.json` (여러 run 묶음)
점수 파일(`logits.npz`)은 `.gitignore`로 제외되므로 따로 보관한다(공용 드라이브 등).

필수 설정 항목: opt, lr, wd, sched, aug, batch_size, ckpt_rule, epochs(또는 total_updates)
기준 설정(tools/collect.py의 REFERENCE)과 다른 항목은 대시보드에 칩으로 표시되고, 같은 설정끼리만 비교된다.
형식 검사: `python3 tools/validate.py results`
