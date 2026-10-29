"""Baseline v2 공통 패키지.

`code/`를 import 경로에 두고 `import v2.<모듈>`로 쓴다. 표준 라이브러리 `code`와 이름이 겹치므로
`import code.v2`처럼 쓰지 않는다. 진입점(`code/v2/train.py`, `code/v2/evaluate.py`, `tools/*_v2.py`)은
파일 위치를 기준으로 `code/`를 sys.path에 넣으므로 실행 위치(CWD)와 무관하다.

이 패키지를 import해도 학습·다운로드·파일 쓰기는 일어나지 않는다.
"""
V2_VERSION = "2.0.0-dev"
