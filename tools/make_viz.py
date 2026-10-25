"""이미 만들어 둔 특징 파일(feat_*/*.npz: test_logit, test_feat, y_test)에서 대시보드용 viz.json을 만든다.
    python3 tools/make_viz.py --owner hyeona --out results/hyeona/viz [--tsne-seeds 11] feat/*.npz
파일 이름은 <loss>_<cond>_s<seed>_b<beta>_g<gamma>.npz 형식(train_path_v5/v6)이어야 한다.
혼동행렬은 모든 파일에, t-SNE는 --tsne-seeds에 든 시드(기본 11)에만 만든다(오래 걸림).
GPU 노드의 job 안이나 내 컴퓨터에서 실행하고, master 노드에서는 돌리지 않는다.
"""
import json, os, re, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "code"))
import numpy as np
import import_csv
from save_run import viz_record

NAME = re.compile(r"^(?P<loss>[a-z_]+?)_(?P<cond>tum_\d+|balanced_1000)_s(?P<seed>\d+)_b(?P<beta>[\d.]+?)_g(?P<gamma>[\d.]+?)\.npz$")


def main():
    a = sys.argv[1:]
    def opt(k, d=None):
        if k in a:
            i = a.index(k); v = a[i + 1]; del a[i:i + 2]; return v
        return d
    owner, out = opt("--owner"), opt("--out")
    seeds = {int(x) for x in opt("--tsne-seeds", "11").split(",") if x}
    if not owner or not out:
        sys.exit(__doc__)
    os.makedirs(out, exist_ok=True)
    for path in a:
        m = NAME.match(os.path.basename(path))
        if not m:
            print("건너뜀(이름 형식이 다름):", path); continue
        loss, cond, seed = m["loss"], m["cond"], int(m["seed"])
        beta, gamma = float(m["beta"]), float(m["gamma"])
        v = import_csv.variant(loss, beta, gamma, dict(aug="flip_rot", sched="cosine_warmup", lr=0.0003))
        run_id = f"{loss}_{cond}_s{seed}" + (f"_{v}" if v else "")
        f = np.load(path)
        feats = f["test_feat"] if seed in seeds else None
        rec = viz_record(owner, run_id, loss, cond, f["test_logit"], f["y_test"], feats, seed=seed)
        with open(os.path.join(out, run_id + ".viz.json"), "w", encoding="utf-8") as g:
            json.dump(rec, g, separators=(",", ":"))
        print(run_id, "t-SNE" if feats is not None else "혼동행렬만", flush=True)


if __name__ == "__main__":
    main()
