PathMNIST-224: TUM 희소 클래스 실험 데이터

확정 구성
- 이미지: 원본 224×224 RGB 픽셀을 보존한 PNG
- 보호 클래스: 8번 TUM (대장 선암 상피)
- 기본 학습: 클래스별 1,000장, 총 9,000장
- TUM 조건: 500 / 200 / 100 / 50장
- 다른 8개 클래스: 항상 동일한 1,000장씩
- 검증: 공식 10,004장 전체, 모든 조건에서 동일
- 테스트: 공식 7,180장 전체, 모든 조건에서 동일
- 실제 저장 이미지: 학습 9,000 + 검증 10,004 + 테스트 7,180 = 26,184장

무작위 선택
- 표본 추출 seed: 11
- NumPy PCG64, 클래스별 SeedSequence([11, class_id])
- 공식 학습 세트의 각 클래스 안에서 중복 없는 균일 무작위 순열을 생성하고 앞 1,000장을 선택함
- TUM의 같은 무작위 순열에서 앞 500/200/100/50장을 사용함
- 50 ⊂ 100 ⊂ 200 ⊂ 500 ⊂ 1,000 관계를 유지함
- 모델 점수, 난도, 이미지 특징을 사용한 선별은 하지 않음
- seed는 선택 결과를 재현하기 위한 값이며, 이미지의 선호 순위를 뜻하지 않음

압축 해제 (Linux / Seraph)
1. 함께 제공된 모든 partNN.tar 파일과 SHA256SUMS.txt를 같은 폴더에 둡니다.
2. Seraph에서는 Slurm으로 계산 노드를 할당받습니다.
3. 압축 파일을 해당 노드의 /local_datasets/<계정>/로 복사합니다.
4. 계산 노드에서 아래 명령을 실행합니다.

   cd "/local_datasets/$USER"
   sha256sum -c SHA256SUMS.txt
   for archive in pathmnist224_TUM_seed11_part*.tar; do
       tar -xf "$archive"
   done

각 TAR는 독립적으로 열리는 압축 묶음이며, 전부 같은 위치에 풀면 하나의 데이터 폴더가 완성됩니다.
TAR 파일을 cat 명령으로 합치지 마세요. 압축 해제 순서는 상관없습니다.
이미지는 PNG 자체가 압축되어 있으므로 TAR에 추가 gzip 압축은 적용하지 않았습니다.
모든 파일을 푼 후 아래 명령으로 개수, 링크, 이미지 무결성을 다시 확인할 수 있습니다.

   python pathmnist224_TUM_seed11/verify_dataset.py

최소 실행 환경: Python 3.9 이상, numpy, Pillow (torchvision은 학습 시 별도 필요)
새 노드에 배정되면 그 노드의 /local_datasets에도 데이터를 준비해야 합니다.
NAS(/data)를 학습 DataLoader 경로로 지정하지 마세요.
압축 해제, 검증, 재생성 스크립트는 마스터 노드에서 실행하지 마세요.

학습 경로
공통 루트: /local_datasets/<계정>/pathmnist224_TUM_seed11

기준선: conditions/balanced_1000/train
TUM 500장: conditions/tum_0500/train
TUM 200장: conditions/tum_0200/train
TUM 100장: conditions/tum_0100/train
TUM 50장: conditions/tum_0050/train

각 조건의 val, test 폴더는 공통 검증/테스트를 참조합니다.
각 train/val/test 아래에는 동일한 9개 클래스 폴더가 있어 ImageFolder 방식으로 읽을 수 있습니다.
00_ADI / 01_BACK / 02_DEB / 03_LYM / 04_MUC / 05_MUS / 06_NORM / 07_STR / 08_TUM
숫자 접두사가 공식 클래스 ID 0~8 순서를 보존합니다.

주의: pool/train에는 항상 클래스별 1,000장이 있습니다.
희소 실험에서는 반드시 해당 conditions/.../train을 지정하세요.
pool 폴더와 conditions 폴더를 서로 분리하거나 일부만 옮기면 상대 심볼릭 링크가 깨집니다.
중복 저장을 줄이기 위해 조건별 폴더가 pool의 실제 PNG를 참조합니다.
Windows에서 심볼릭 링크를 지원하지 않는 해제 도구를 사용하면 정상 구성되지 않을 수 있습니다.
서버의 Linux tar로 압축 해제하는 방식을 권장합니다.

실험 원칙
- 각 조건/방법은 동일한 사전학습 체크포인트에서 독립적으로 시작하세요.
- 1,000장 학습 모델을 50장 실험의 초기 모델로 재사용하지 마세요.
- 비교 방법들은 동일한 이미지 목록을 사용하세요.
- 검증/테스트에는 무작위 학습용 증강을 적용하지 마세요.
- 미선택 학습 이미지는 이 전달본에 포함하지 않았습니다.
- 공식 split 소속은 보존했으며, train/val이 환자 단위로 독립이라는 보장은 추가하지 않았습니다.

기록 파일
- dataset_config.json: 공식 출처, 해시, 클래스, seed, 조건별 개수
- selection_indices.json: 클래스별 무작위 선택 순서 1,000개
- manifests/train_pool.csv, val_pool.csv, test_pool.csv: 실제 PNG 목록과 픽셀 SHA-256
- manifests/*_train.csv: 조건별 학습 이미지 목록
- validation_report.json: 제작 단계 검증 결과
- rebuild_from_official_npz.py: 공식 NPZ에서 동일한 구성을 다시 생성하는 코드

재생성 예시 (공식 원본 NPZ 필요, 계산 노드에서 실행)
python rebuild_from_official_npz.py --source "/local_datasets/$USER/pathmnist_224.npz" --out "/local_datasets/$USER/new_dataset" --seed 11

출처 및 이용 조건
- MedMNIST+ 공식 배포: https://zenodo.org/records/10519652
- 공식 PathMNIST-224 MD5: 2c51a510bcdc9cf8ddb2af93af1eadec
- 원천 데이터: https://zenodo.org/records/1214456
- 데이터 라이선스: Creative Commons Attribution 4.0 International
  https://creativecommons.org/licenses/by/4.0/
- 이번 변경: 학습 표본 무작위 추출, 픽셀 보존 PNG 변환, 폴더 재구성, 조건별 링크 및 목록 생성
- 데이터 저작권자는 원저작자이며, 이 재구성에 대한 원저작자의 보증이나 승인을 의미하지 않습니다.
- 임상 진단용 데이터/모델로 제공하는 것이 아닙니다.

인용
Yang, J. et al. MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data 10, 41 (2023). DOI: 10.1038/s41597-022-01721-8
Yang, J., Shi, R., Ni, B. MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis. ISBI (2021).
Kather, J. N. et al. Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study. PLOS Medicine 16(1), e1002730 (2019). DOI: 10.1371/journal.pmed.1002730
Kather, J. N., Halama, N., Marx, A. 100,000 histological images of human colorectal cancer and healthy tissue. Zenodo. DOI: 10.5281/zenodo.1214456
