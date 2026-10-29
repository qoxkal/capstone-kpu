"""v2 테스트 공용 합성 자료. 실데이터처럼 보이는 결과를 results/에 만들지 않는다 (모두 임시 폴더).

- 합성 전달본: 전달본과 같은 열·경로 규칙(pool/<split>/<class>/<split>_<idx:06d>.png), 이미지는 8x8 RGB.
  클래스당 train 후보 1,100장 중 1,000장을 선택, val 12장, test 8장.
- FIXTURE 프로토콜: P2와 같은 구조, tiny_cnn·8px·12 update (CPU에서 수 초).
"""
import atexit
import copy
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

SIZE = 8
LEGACY_NAMES = ("adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
                "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium")
FOLDERS = ("00_ADI", "01_BACK", "02_DEB", "03_LYM", "04_MUC", "05_MUS", "06_NORM", "07_STR", "08_TUM")
PER = {"train": 1100, "val": 12, "test": 8}
_CACHE = {}


def load_tool(name):
    spec = importlib.util.spec_from_file_location(f"tool_{name}", os.path.join(ROOT, "tools", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def image(split, idx, c):
    a = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    flat = a.reshape(-1)
    flat[:8] = np.frombuffer(np.int64(idx).tobytes(), dtype=np.uint8)
    flat[8] = {"train": 1, "val": 2, "test": 3}[split]
    a[2:, :, c % 3] = 30 + 25 * c          # 클래스마다 다른 색 (작은 모델이 배울 수 있게)
    return a


def pix_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def copy_legacy_results(dst):
    """저장소 results/에서 legacy(schema 1) 결과만 복사한다. 실제 v2 run·분석 파일은 빼서
    테스트가 저장소에 쌓이는 실제 결과 수에 영향을 받지 않게 한다."""
    src = os.path.join(ROOT, "results")

    def ignore(d, names):
        skip = set()
        if os.path.abspath(d) == os.path.abspath(src) and "analysis" in names:
            skip.add("analysis")
        for n in names:
            p = os.path.join(d, n, "run.json")
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    if json.load(f).get("schema") == 2:
                        skip.add(n)
        return skip

    shutil.copytree(src, dst, ignore=ignore)
    return dst


def make_delivery(root, write_images=True, seed=5):
    """합성 전달본을 root/에 만든다. 반환: selection dict."""
    from PIL import Image
    rng = np.random.Generator(np.random.PCG64(seed))
    os.makedirs(os.path.join(root, "manifests"), exist_ok=True)
    selection, rows = {}, {s: [] for s in PER}
    for split, n in PER.items():
        for c in range(9):
            idx = [c * n + j for j in range(n)]
            if split == "train":
                chosen = [int(i) for i in rng.permutation(idx)[:1000]]
                selection[str(c)] = chosen
                rank = {i: k + 1 for k, i in enumerate(chosen)}
                idx = chosen
            for i in idx:
                a = image(split, i, c)
                rel = f"pool/{split}/{FOLDERS[c]}/{split}_{i:06d}.png"
                if write_images:
                    p = os.path.join(root, rel)
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    Image.fromarray(a).save(p)
                rows[split].append(dict(path=rel, split=split, source_index=i, class_id=c, class_name=LEGACY_NAMES[c],
                                        selection_rank=rank[i] if split == "train" else "", pixel_sha256=pix_hash(a)))
    for split, rs in rows.items():
        with open(os.path.join(root, "manifests", f"{split}_pool.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["path", "split", "source_index", "class_id", "class_name",
                                              "selection_rank", "pixel_sha256"])
            w.writeheader()
            w.writerows(sorted(rs, key=lambda r: r["source_index"]))
    jdump(selection, os.path.join(root, "selection_indices.json"))
    jdump({"source_md5": None, "note": "synthetic fixture"}, os.path.join(root, "dataset_config.json"))
    jdump({"status": "synthetic"}, os.path.join(root, "validation_report.json"))
    return selection


def jdump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def jload(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fixture():
    """프로세스당 한 번 만드는 공용 자료: (tmp, delivery_root, manifests_dir)."""
    if "base" not in _CACHE:
        tmp = tempfile.mkdtemp(prefix="v2fix-")
        atexit.register(shutil.rmtree, tmp, True)
        deliv = os.path.join(tmp, "pathmnist224_TUM_seed11")
        make_delivery(deliv)
        man = os.path.join(tmp, "manifests", "pm224_v2_p11")
        load_tool("build_data_v2").main(["build", "--legacy-dir", deliv, "--out", man, "--image-size", str(SIZE)])
        _CACHE["base"] = (tmp, deliv, man)
    return _CACHE["base"]


def fixture_protocol(tmp, head="linear", **over):
    p = copy.deepcopy(jload(os.path.join(ROOT, "configs", "protocol_p2.json")))
    p["protocol_id"] = "FIXTURE-tiny-" + head
    p["model"] = dict(arch="tiny_cnn", width=8, pretrained=None, head=head,
                      logit_scale=30.0 if head == "cosine" else None, weights_sha256=None)
    p["input"]["size"] = SIZE
    p["batch_size"] = 16
    p["eval_batch_size"] = 64
    p["budget"]["total_updates"] = 12
    p["schedule"]["warmup_updates"] = 2
    p["validation"]["every_updates"] = 4
    p["drw"]["start_update"] = 9
    p["losses"]["arce"]["E"] = 3
    for k, v in over.items():
        p[k] = v
    path = os.path.join(tmp, f"protocol_{p['protocol_id']}_{len(os.listdir(tmp))}.json")
    jdump(p, path)
    return path


def write_copy_generated(tmp, man, subset, cond, kmax, name="gencopy"):
    """null test용: 생성본 = 부모 원본의 픽셀 복사 (fixture_mode에서만 허용)."""
    from PIL import Image
    from v2.manifests import GEN_COLUMNS, V2Manifests
    m = V2Manifests(man)
    gen_root = os.path.join(tmp, name)
    rows = []
    for parent in m.tum_parents(subset, cond):
        r = m.by_id[parent]
        a = image("train", r["source_index"], 8)
        for j in range(1, kmax):
            rel = f"{subset}/{r['source_index']:06d}_g{j:02d}.png"
            p = os.path.join(gen_root, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            Image.fromarray(a).save(p)
            rows.append(dict(generated_id=f"{subset}_{r['source_index']}_g{j}", gen_version="copy_v0",
                             generation_config_hash="0" * 64, parent_original_id=parent, slot_j=j, attempt=1,
                             gen_seed=j, model_name="copy", model_sha256="", prompt="", params_json="{}",
                             parent_pixel_sha256=r["pixel_sha256"], pixel_sha256=pix_hash(a), qc_auto="pass",
                             qc_human_a="not_reviewed", qc_human_b="not_reviewed", qc_model_agree="",
                             status="accepted", replaced_from="", relative_path=rel))
    gm = os.path.join(gen_root, "generated.csv")
    with open(gm, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GEN_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    binding = dict(gen_version="copy_v0", generation_config_hash="0" * 64, subset_id=subset, cond=cond,
                   max_attempts_per_parent_slot=3, max_slot=kmax - 1,
                   provenance=dict(generator_finetune_original_ids=[], qc_selection_original_ids=[],
                                   pretrained_model_history="none (pixel copy fixture)"))
    gb = os.path.join(gen_root, f"binding_{cond}.json")
    jdump(binding, gb)
    return gen_root, gm, gb, rows, binding


def train_args(tmp, man, deliv, protocol, results, **kw):
    a = ["--protocol", protocol, "--manifests", man, "--pool-root", deliv,
         "--cache-root", os.path.join(tmp, "cache"), "--artifacts-root", os.path.join(tmp, "artifacts"),
         "--results-root", results, "--owner", kw.pop("owner", "hyeona"), "--no-git", "--device", "cpu"]
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            a.append(flag)
        elif v is not False and v is not None:
            a += [flag, str(v)]
    return a
