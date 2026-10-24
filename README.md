# 캡스톤: 희소 클래스(TUM) 성능 개선 실험

## 구조
- `code/`    학습·평가 코드, `save_run.py`(결과 저장 공통 함수)
- `results/` run마다 `run.json` (작은 파일만)
- `tools/`   `collect.py`(합치기), `build_dashboard.py`와 `dash_template.html`(대시보드)
- `.github/workflows/dashboard.yml` push하면 대시보드를 자동으로 만들어 GitHub Pages에 올린다

## 결과 올리는 방법
1. 학습 끝에 `save_run(...)` 호출 (`code/save_run.py` 맨 위 사용 예 참고)
2. 서버에서 만들어진 `results/` 를 내 컴퓨터로 내려받는다 (scp)
3. `git add results && git commit && git push`
4. 1~2분 뒤 대시보드가 갱신된다

## 올리지 않는 것
점수 파일(`*.npz`), 체크포인트, 데이터셋, 서버 비밀번호·토큰. (`.gitignore` 참고)

## 내 컴퓨터에서 대시보드 확인
    python3 tools/collect.py results runs.json
    python3 tools/build_dashboard.py runs.json site/index.html
