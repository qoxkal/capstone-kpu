"""results/ 아래 파일이 약속한 형식인지 검사한다. 하나라도 어긋나면 종료 코드 1(= Actions 실패).
    python3 tools/validate.py results
검사: run.json 필수 항목·owner·지표 범위 / *.runs.json / csv 열 / 큰 파일 / 토큰처럼 보이는 문자열
schema 2(baseline v2) run.json은 code/v2/results.py의 규칙(상태·run_uid·해시·지표별 범위, NLL/Brier>1 허용,
NaN 금지, trained-only 허용)으로 검사하고, results/analysis/*.json은 analysis/selection_lock 형식을 검사한다.
"""
import csv, glob, json, os, re, sys

OWNERS = {"hyeona", "cheolmin", "bomin"}
REQUIRED_CFG = ["opt", "lr", "wd", "sched", "aug", "batch_size", "ckpt_rule"]  # 그리고 epochs 또는 total_updates
REQUIRED_METRICS = ["acc", "macro_f1", "tum_recall", "tum_precision", "tum_f1"]
CSV_COLS = ["loss", "cond", "seed", "beta", "gamma", "test_acc", "test_f1", "tum_recall", "tum_precision",
            "tum_f1", "others_recall", "best_val_f1", "opt", "lr", "wd", "sched", "aug", "batch_size",
            "total_updates", "last_test_f1", "last_tum_recall", "last_tum_precision"] + [f"recall_c{i}" for i in range(9)]
MAX_MB = 20  # viz.json은 run당 약 100KB
SECRET = re.compile(r"(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
errors = []


def err(path, msg):
    errors.append(f"{path}: {msg}")


def check_record(r, path, folder_owner=None):
    for k in ["run_id", "owner", "method", "cond", "seed", "config", "metrics"]:
        if k not in r:
            err(path, f"'{k}' 항목이 없음")
    if errors and "config" not in r:
        return
    if r.get("owner") not in OWNERS:
        err(path, f"owner는 {sorted(OWNERS)} 중 하나여야 함 (지금: {r.get('owner')!r})")
    if folder_owner and r.get("owner") != folder_owner:
        err(path, f"폴더 작성자({folder_owner})와 owner({r.get('owner')})가 다름")
    miss = [k for k in REQUIRED_CFG if k not in r.get("config", {})]
    cfg = r.get("config", {})
    if "epochs" not in cfg and "total_updates" not in cfg:
        miss.append("epochs")
    if miss:
        err(path, f"config에 없는 항목: {miss}")
    m = r.get("metrics", {})
    for k in REQUIRED_METRICS:
        v = m.get(k)
        if not isinstance(v, (int, float)) or not 0 <= v <= 1:
            err(path, f"metrics.{k}가 0~1 사이 숫자가 아님: {v!r} (퍼센트가 아니라 0~1로 저장)")


def check_viz(v, path):
    for k in ["owner", "run_id", "confusion"]:
        if k not in v:
            err(path, f"'{k}' 항목이 없음")
            return
    c = v["confusion"]
    if not (isinstance(c, list) and len(c) == 9 and all(isinstance(x, list) and len(x) == 9 and all(isinstance(n, int) and n >= 0 for n in x) for x in c)):
        err(path, "confusion은 0 이상 정수의 9x9 표여야 함")
    if "xy" in v and not (len(v["xy"]) == len(v.get("y", [])) == len(v.get("p", []))):
        err(path, "xy, y, p의 길이가 다름")


def _reject_constant(name):
    raise ValueError(f"{name}는 JSON에 쓸 수 없음 (NaN/Infinity 금지, 없는 값은 null)")


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f, parse_constant=_reject_constant)


SEEN_UID = {}


def check_record_v2(r, path, folder_owner=None):
    """schema 2 run: 필수 필드·상태·해시·지표 범위는 code/v2/results.py의 validate_run과 같은 규칙."""
    from v2.results import validate_run
    for e in validate_run(r):
        err(path, e)
    if folder_owner and r.get("owner") != folder_owner:
        err(path, f"폴더 작성자({folder_owner})와 owner({r.get('owner')})가 다름")
    check_weights_v2(r, path)
    uid = r.get("run_uid")
    if uid:
        prev = SEEN_UID.get(uid)
        if prev and prev[1] != json.dumps(r, sort_keys=True):
            err(path, f"같은 run_uid가 다른 내용으로 {prev[0]}에도 있음")
        SEEN_UID.setdefault(uid, (path, json.dumps(r, sort_keys=True)))


def check_weights_v2(r, path):
    """사전학습 가중치를 쓴 v2 run은 provenance.weights_sha256이 configs/verified_weights.json과 같아야 한다."""
    from v2.config import verified_weight_sha256
    if not r.get("config", {}).get("pretrained"):
        return
    try:
        expected = verified_weight_sha256(dict(arch="resnet18", pretrained="IMAGENET1K_V1"))  # P2·P2-cos 공통 고정값
    except (KeyError, OSError) as e:
        err(path, f"확인된 가중치 목록을 읽을 수 없음: {e}")
        return
    got = r.get("provenance", {}).get("weights_sha256")
    if got != expected:
        err(path, f"사전학습 가중치 SHA256이 configs/verified_weights.json과 다름 ({str(got)[:12]}... != {expected[:12]}...)")


def check_analysis(r, path):
    kind = r.get("record_kind")
    if r.get("schema") != 2 or kind not in ("analysis", "selection_lock"):
        err(path, "results/analysis/*.json은 schema 2의 analysis 또는 selection_lock이어야 함")
        return
    need = ["registry_id", "family", "family_status", "created"] if kind == "analysis" else \
        ["selection_id", "status", "rule", "candidates", "selected", "inputs_hash", "protocol_hashes", "created"]
    for k in need:
        if k not in r:
            err(path, f"'{k}' 항목이 없음")


def main(root):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if not os.path.isfile(p):
            continue
        if os.path.getsize(p) > MAX_MB * 1024 * 1024:
            err(p, f"{MAX_MB}MB보다 큼 (데이터·체크포인트는 올리지 말 것)")
        if p.endswith((".pt", ".pth", ".ckpt", ".npy")) or os.path.basename(p) in ("train.npz", "pathmnist_224.npz"):
            err(p, "데이터/모델 파일은 올리지 않음")
        if p.endswith((".json", ".csv", ".md", ".txt", ".py", ".sh")):
            try:
                t = open(p, encoding="utf-8").read()
            except UnicodeDecodeError:
                continue
            if SECRET.search(t):
                err(p, "토큰/비밀키처럼 보이는 문자열이 있음. 지우고 토큰을 폐기할 것")
        rel = os.path.relpath(p, root).split(os.sep)
        try:
            if p.endswith("run.json"):
                r = load_json(p)
                if r.get("schema") == 2:
                    check_record_v2(r, p, rel[0] if len(rel) > 2 else None)
                else:
                    check_record(r, p, rel[0] if len(rel) > 2 else None)
            elif p.endswith("viz.json"):
                check_viz(load_json(p), p)
            elif p.endswith(".runs.json"):
                for i, r in enumerate(load_json(p)):
                    check_record(r, f"{p}[{i}]")
            elif rel[0] == "analysis" and p.endswith(".json"):
                check_analysis(load_json(p), p)
            elif p.endswith(".json"):
                load_json(p)
            elif p.endswith(".csv") and len(rel) == 3 and rel[1] == "csv":
                with open(p, encoding="utf-8") as f:
                    cols = csv.DictReader(f).fieldnames or []
                miss = [c for c in CSV_COLS if c not in cols]
                if miss:
                    err(p, f"CSV에 없는 열: {miss}")
                if rel[0] not in OWNERS:
                    err(p, f"폴더 이름은 {sorted(OWNERS)} 중 하나여야 함")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as e:
            err(p, f"읽을 수 없음: {e}")
    if errors:
        print(f"검사 실패 {len(errors)}건")
        for e in errors[:30]:
            print(" -", e)
        if len(errors) > 30:
            print(f" ... 외 {len(errors) - 30}건")
        sys.exit(1)
    print("검사 통과")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
