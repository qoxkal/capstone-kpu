## 무엇을 바꿨나
<!-- 한두 줄 -->

## 올리기 전 확인 (모두 체크)
- [ ] `git add .` 없이 필요한 경로만 올렸다
- [ ] 데이터셋·체크포인트(`*.pt`)·점수 파일(`*.npz`)·토큰·서버 계정 정보가 없다
- [ ] `python3 tools/validate.py results` 가 "검사 통과"다
- [ ] 이름 규칙(owner/method/cond/seed)을 지켰다 (AGENTS.md 2번)
- [ ] 서버에서 AI 도구를 실행하지 않았다

## 공통 코드(`code/`, `REFERENCE`)를 바꿨다면
- [ ] 기존 결과를 다시 돌려야 하는가? (예 / 아니오, 이유)
- [ ] 팀원 1명 이상이 확인했다

## baseline v2(`code/v2`, `configs/`, `data_manifests/`)를 바꿨다면
- [ ] `cd tests && python -m unittest discover -v` 통과 (torch 부분 포함 여부를 적음)
- [ ] 프로토콜·비교 명세 값을 바꿨다면 새 `protocol_id`/`registry_id`를 만들고 `docs/BASELINE_V2.md` 변경 이력에 적었다
- [ ] 커밋된 `tum_order.json`을 다시 쓰지 않았다
- [ ] 실제로 확인하지 않은 해시·경로·GPU 측정값·QC 판정을 넣지 않았다
