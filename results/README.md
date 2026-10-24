# results/ 규칙

run 하나당 `results/<방법>/<run_id>/run.json` 파일 하나. `code/save_run.py`의 `save_run()`이 만든다.
점수 파일(`logits.npz`)은 `.gitignore`로 제외되므로 따로 보관한다(공용 드라이브 등).

필수 설정 항목: opt, lr, wd, sched, aug, batch_size, epochs, ckpt_rule
기준 설정(tools/collect.py의 REFERENCE)과 다른 항목은 대시보드에 칩으로 표시되고, 같은 설정끼리만 비교된다.
