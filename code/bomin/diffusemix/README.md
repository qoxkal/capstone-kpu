# DiffuseMix 시험 생성 (보민)

프롬프트·해상도·설정을 정하기 위한 시험용 코드. 학습에 쓸 정식 생성본은 새 데이터가 확정된 뒤 만든다.

서버에서는 이 폴더를 `/data/<계정>/capstone/diffusemix/`에 두고 `capstone` 폴더에서 실행한다 (`scripts/prep_data.sh`를 같이 씀).

1. `sbatch diffusemix/setup_env.sh` : `capstone` 환경 위에 venv(`/data/<계정>/venvs/ip2p`)를 만들어 diffusers 등 설치, 모델 다운로드, 1장 생성 점검
2. `sbatch diffusemix/run_gen_test.sh v0 --n 10 --part 1` : 원본 10장 중 반(홀수번째) x `prompts_test.txt` 프롬프트

- 원본은 옛 데이터 `tum_0050`의 **train** TUM에서만 고른다.
- 결과는 `/data/<계정>/gen_test/<이름>/`에 `raw/`, `mix_nofrac/`, `mix_frac/`(프랙탈 폴더를 줄 때만), `grid/` 아래 프롬프트별 하위 폴더(예: `p00_mosaic/`), `manifest.csv`, `run_config.json`으로 저장된다.
- 프랙탈 이미지는 `--fractal_dir`로 준다. 원논문 프랙탈 이미지 출처는 논문에 없어서 아직 준비되지 않았다.
- 논문에 없는 값(step 수, guidance, 해상도 처리, 원본당 장수 m)은 옵션이고 manifest와 run_config.json에 기록된다.
- `manifest.csv`의 `tum_prob`, `label_kept`는 비워 둔다. 라벨 보존 검수(현아 스크립트)에서 채운다.
