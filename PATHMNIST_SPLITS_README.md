# PathMNIST: 모든 클래스의 희소 조건 생성

> **baseline v2와의 관계 (2026-10-29 추가).** 이 문서의 도구(`tools/prepare_pathmnist_splits.py`)는 공식 NPZ에서
> *새 풀을 뽑는* 도구이며 그대로 둔다. baseline v2는 새 풀을 뽑지 않고, 이미 전달된 `pathmnist224_TUM_seed11`의
> 고정 풀을 `tools/build_data_v2.py`(별도 importer)로 가져온다 (`docs/DATA_V2.md`). 두 도구는 난수 규칙과 파일 이름
> (`00000029.png` vs `train_000029.png`)이 달라 서로를 대신하지 않는다.

공식 `pathmnist_224.npz`의 **train split만** 사용하여 클래스별 1,000장의 기준 풀을 먼저 선택합니다. 각 클래스의 동일한 순서에서 앞의 500, 200, 100, 50, 10장을 가져옵니다. 따라서 10장 ⊂ 50장 ⊂ 100장 ⊂ 200장 ⊂ 500장 ⊂ 1,000장입니다. 복원 추출과 이미지 증강으로 개수를 채우지 않습니다.

검증셋과 테스트셋은 NPZ에 있는 모든 이미지를 그대로 사용합니다. 데이터 내용이 동일한지는 파일 단위 SHA256으로 기록합니다. 이는 입력 파일 식별용이며 공식 배포본인지 인증하거나 환자 단위 중복을 검사하는 기능은 아닙니다.

## 파일

- `tools/prepare_pathmnist_splits.py`: 고정 이미지 목록 생성, 선택적인 PNG 저장과 기존 폴더 구조 생성.
- `code/pathmnist_manifest_dataset.py`: 생성한 목록과 PNG 풀을 사용하는 공통 PyTorch Dataset.
- `tests/test_splits.py`: 크기, 포함 관계, 시드, 평가셋 보존, PNG 내용과 로더 검사.

현재 GitHub 저장소의 최상위에 이 세 폴더를 합치면 됩니다. 기존 파일을 수정하지 않습니다. 기존 학습 코드와 대시보드가 새 조건을 자동 지원하는 것은 아닙니다. 아래 통합 주의사항을 읽으세요.

## 준비

Python 3.11을 권장합니다. 생성에는 NumPy, PNG 저장과 이미지 읽기에는 Pillow가 필요합니다. 공통 로더는 `__len__`과 `__getitem__`을 제공하는 map-style 객체이며, 학습 시 PyTorch DataLoader와 연결합니다. 이전에 만든 공통 requirements.txt의 패키지로 충족됩니다. 별도의 clustering 패키지는 필요 없습니다.

공식 MedMNIST 배포처에서 `pathmnist_224.npz`를 준비하세요.
- https://medmnist.com/
- https://github.com/MedMNIST/MedMNIST

생성 스크립트는 자동 다운로드를 하지 않습니다. 28픽셀 파일을 224픽셀 데이터인 것처럼 사용하지 않도록 기본 입력 크기를 검사합니다. `--image-size`는 입력 크기 검사 옵션이며 크기 변경 기능이 아닙니다.

Seraph에서는 데이터 해제, 대량 읽기, PNG 생성, 검증을 할당받은 계산 노드에서 실행하세요. AI 에이전트를 Seraph 서버에서 실행하지 마세요. 경로는 본인 환경에 맞게 지정하세요.

## 1. 기본 생성: 51개 조건

저장소 최상위에서 실행합니다. 출력 경로는 아직 존재하지 않아야 합니다.

```bash
python tools/prepare_pathmnist_splits.py \
  --npz /path/to/pathmnist_224.npz \
  --out /path/to/pathmnist_pool11_subset11 \
  --pool-seed 11 --subset-seed 11 \
  --export-png
```

결과:

| 조건 종류 | 조건 수 | 구성 |
|---|---:|---|
| balanced_1000 | 1 | 모든 클래스 1,000장 |
| 한 클래스만 희소 | 45 | 9개 클래스 각각을 500/200/100/50/10장으로, 나머지는 1,000장 유지 |
| 모든 클래스가 희소 | 5 | 모든 클래스를 동일하게 500/200/100/50/10장으로 |

기본 생성은 모든 클래스별 개수 조합 6^9개를 나열하지 않습니다. 필요한 다중 희소 조건을 추가로 지정하세요.

클래스 순서는 ADI(0), BACK(1), DEB(2), LYM(3), MUC(4), MUS(5), NORM(6), STR(7), TUM(8)입니다.

조건 이름 예:
- `adi_0050`: ADI 50장, 나머지 각 1,000장.
- `tum_0010`: TUM 10장, 나머지 각 1,000장.
- `all_0100`: 모든 클래스 각 100장.

`--export-png`를 빼면 작은 목록과 설정 파일만 생성합니다. 이 모드만으로 공통 로더를 실행할 수는 없습니다. 이후 이미지를 저장하려면 동일한 NPZ와 시드로 **새 출력 디렉터리**에 `--export-png`를 붙여 다시 생성하세요.

## 2. 여러 클래스를 동시에 희소하게 만들기

ADI와 TUM을 같은 개수로 함께 줄이는 5개 조건을 추가합니다. 기본 51개에 추가되어 총 56개가 됩니다.

```bash
python tools/prepare_pathmnist_splits.py \
  --npz /path/to/pathmnist_224.npz \
  --out /path/to/pathmnist_group_adi_tum \
  --group ADI,TUM --export-png
```

세 클래스도 가능합니다. `--group ADI,LYM,TUM` 또는 `--group 0,3,8`을 사용하세요. `--group`은 여러 번 지정할 수 있습니다.

클래스마다 서로 다른 개수도 지정할 수 있습니다.

```bash
python tools/prepare_pathmnist_splits.py \
  --npz /path/to/pathmnist_224.npz \
  --out /path/to/pathmnist_custom \
  --no-default-conditions \
  --condition ADI=50,TUM=10 \
  --condition ADI=200,LYM=100,TUM=50 \
  --export-png
```

이 예는 기준선과 사용자 지정 두 조건만 만듭니다. 미지정 클래스는 각 1,000장입니다. 조건 이름은 각각 `sparse_c0n0050_c8n0010`, `sparse_c0n0200_c3n0100_c8n0050`입니다. 지원하는 개수는 1,000, 500, 200, 100, 50, 10입니다.

## 3. 시드와 재현성

- `pool-seed`: 원본 train에서 클래스별 1,000장을 선택. 기본 11.
- `subset-seed`: 선택된 1,000장 안의 순서를 정해 희소 부분집합을 선택. 기본 11.
- 학습 시드: 모델 초기화, 배치 순서, 증강에 사용. 이 스크립트와 별도로 기록.

pool-seed=11을 유지하고 subset-seed=11/22/33으로 바꾸면 기준 풀의 구성은 고정되고 희소 이미지 구성이 바뀝니다. 기준선은 순서만 바뀌며 같은 이미지 집합입니다. 동일한 기준선 학습 결과를 서로 독립된 반복인 것처럼 중복 집계하지 마세요.

모든 클래스의 부분집합을 만들어두므로 여러 클래스를 희소하게 지정하더라도 기존 단일 희소 조건과 동일한 이미지를 사용합니다. 예를 들어 `adi_0050`의 ADI 50장은 `sparse_c0n0050_c8n0010`의 ADI 50장과 같습니다.

SHA256, 생성 코드 버전, NumPy 버전, 시드, 원본 클래스 수, 전체 인덱스 목록을 저장합니다. 팀은 시드만 전달하지 말고 생성한 manifest를 확정하여 공유하세요.

**기존 팀 데이터와의 관계:** 이 코드는 공식 NPZ에서 새 기준 풀을 뽑습니다. 기존 `pathmnist224_TUM_seed11` 폴더와 시드 숫자가 같아도 같은 이미지가 아닙니다 (난수 규칙이 다름). 이 도구로 만든 데이터의 결과는 기존 결과와 구분하세요.
(수정: 이 문단은 처음에 "기존 1,000장의 원본 인덱스가 없다"고 적었으나, 전달본에는 `selection_indices.json`과 원본 인덱스·픽셀 해시가 든 manifest가 있다. baseline v2는 그 전달본을 그대로 쓴다.)

## 4. 출력 내용과 팀 공유

- `metadata.json`: 입력 파일 해시, 시드, 클래스 순서, 버전.
- `summary.csv`: 조건별 9개 클래스 수와 전체 학습 이미지 수.
- `manifests/class_pools.json`: 각 클래스의 순서 있는 1,000개 train 인덱스.
- `manifests/conditions/*.json`: 조건별 학습 이미지 인덱스.
- `manifests/evaluation.json`: 원본 val/test 전체 인덱스. 조건 간 공유.
- `pool/train`, `pool/val`, `pool/test`: `--export-png` 사용 시 실제 PNG.
- `conditions/`: 기존 폴더 형태가 필요한 경우에만 생성.

인덱스는 원본 NPZ의 해당 split에서의 행 번호입니다. 예를 들어 train의 0번과 test의 0번은 서로 다른 이미지입니다. PNG 이름에 이 인덱스를 기록하므로 원본과 대조할 수 있습니다.

코드, metadata, summary, manifests는 GitHub에서 공유하고, 원본 NPZ와 PNG 풀은 서버나 데이터 공유 저장소에 보관하세요. 출력 디렉터리의 `.gitignore`는 `pool/`, `conditions/`, `*.npz`를 제외합니다. 파일은 학습 중 수정하지 마세요.

NPZ 이미지 배열은 전체를 메모리에 적재하지 않고 행 단위로 읽어 PNG로 변환합니다. 그래도 224픽셀 원본 전체를 순차적으로 읽고 PNG를 저장하는 데 시간과 저장 공간이 필요합니다. 공식 배열 3개가 C-contiguous uint8 RGB 형식이어야 합니다.

PNG는 기준 풀 9,000장과 원본 val/test만 한 번 저장합니다. 정규화와 무작위 증강을 PNG에 적용하지 않습니다.

## 5. 공통 로더 사용 예

다음은 `code/`에 둔 학습 파일에서 사용할 수 있는 예입니다. 학습기 자체를 제공하는 예는 아닙니다.

```python
from torch.utils.data import DataLoader
from torchvision import transforms
from pathmnist_manifest_dataset import PathMNISTManifestDataset

root = '/path/to/pathmnist_custom'
condition = 'sparse_c0n0050_c8n0010'
normalize = transforms.Normalize(
    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
)
# 평가용 전처리. 학습 증강은 팀 규칙에 맞춰 명시적으로 추가합니다.
transform = transforms.Compose([transforms.ToTensor(), normalize])
train_set = PathMNISTManifestDataset(root, condition, 'train', transform)
val_set = PathMNISTManifestDataset(root, condition, 'val', transform)
test_set = PathMNISTManifestDataset(root, condition, 'test', transform)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True, drop_last=False)
val_loader = DataLoader(val_set, batch_size=256, shuffle=False)
test_loader = DataLoader(test_set, batch_size=256, shuffle=False)
```

`transform=None`일 때는 PIL 이미지와 정수 라벨을 반환합니다. 기본 DataLoader에서 텐서 배치를 얻으려면 위처럼 ToTensor를 전달하세요. 샘플 경로의 클래스 순서는 고정되고 train_loader에서 shuffle합니다.

val/test는 condition과 무관하게 동일합니다. 테스트는 실험 선택이나 이미지 선택에 사용하지 않습니다. 원본 이미지의 병리학적 환자/슬라이드 그룹을 새로 분리하는 기능은 없습니다.

## 6. 기존 PNG 폴더 로더와 연결

현아와 보민 코드가 기대하는 `conditions/<조건>/<train|val|test>/<00_ADI...08_TUM>/*.png`도 만들 수 있습니다.

```bash
python tools/prepare_pathmnist_splits.py \
  --npz /path/to/pathmnist_224.npz \
  --out /path/to/pathmnist_legacy_layout \
  --export-png --folder-mode hardlink
```

hardlink 모드는 이미지 파일의 실제 데이터를 반복 저장하지 않습니다. 같은 파일시스템 내 하드링크를 지원해야 합니다. 생성 후 개별 PNG를 수정하면 이를 참조하는 다른 조건에도 영향을 주므로 읽기 전용 데이터로 취급하세요. 지원하지 않는 파일시스템이면 `--folder-mode copy`를 사용할 수 있지만, 이미지가 조건별로 중복 저장되어 용량이 크게 증가합니다. `none`과 공통 manifest 로더의 조합이 가장 간단합니다.

현아 코드에서는 `PATHMNIST_ROOT`를 생성 루트로 지정하고, **데이터 버전과 시드마다 서로 다른 `PATHMNIST_CACHE`**를 지정하세요. 기존 캐시를 재사용하면 이전 데이터가 조용히 로드될 수 있습니다.

보민 코드에서는 `--data_root`를 생성 루트로 지정합니다. 다만 현재 `train.py`의 `--cond` 허용값 목록은 TUM 조건으로 제한되어 있어 새 조건을 쓰려면 인자 검증을 확장하거나 공통 로더를 연결해야 합니다.

## 7. 기존 결과/대시보드와 통합 시 주의

기존 `collect.py`는 TUM 개수 중심으로 조건을 해석하므로 새 ADI/다중 희소 조건이 누락될 수 있습니다. 또한 `save_run.py`는 TUM 지표를 중심으로 저장합니다. 이 패키지는 기존 결과 스키마나 대시보드를 임의로 바꾸지 않습니다.

다중 희소 실험을 정식 비교하려면 각 run에 데이터 버전, 두 선택 시드, 희소 클래스 목록, 전체 9개 클래스 수를 기록하고, 모든 클래스의 Precision/Recall/F1/AP와 Macro 지표를 평가하도록 공통 평가 코드를 확장하세요. 같은 설정으로 묶을 때 데이터 조건도 비교 키에 포함해야 합니다. 공통 코드 변경은 팀 저장소 규칙대로 PR에서 검토하세요.

이 생성기는 충분한 원본 후보에서 표본 수를 통제하는 실험입니다. 실세계의 라벨 획득 과정을 재현하거나 모든 임상적 희소성을 모사하는 것은 아닙니다.

## 8. 검사

```bash
python -m unittest discover -s tests -v
```

테스트는 클래스당 1,100장의 작은 합성 이미지를 만들고 실제 1,000/500/200/100/50/10장 분할을 검증합니다. 이미지 크기는 테스트에서만 4x4입니다. 공식 224픽셀 데이터로 전체 생성하거나 GPU 학습을 실행한 검증은 아닙니다.

출력 디렉터리가 이미 있으면 중단합니다. 실패한 작업의 임시 생성물만 삭제하며 기존 출력은 덮어쓰지 않습니다. 재실험에는 새 데이터 버전 디렉터리를 사용하세요.
