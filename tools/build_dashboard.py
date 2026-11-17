"""runs.json을 대시보드 HTML(site/index.html)로 만든다.
    python3 tools/build_dashboard.py runs.json site/index.html [results]
results 폴더를 주면 그 안의 t-SNE 좌표 파일(viz.json)을 site/viz/ 로 복사한다(그림 탭이 불러다 씀).
템플릿에는 <html>/<head>/<body>가 없으므로 여기서 문서 뼈대를 씌운다.
공개 페이지에 서버 경로·비공개 artifact 정보가 섞이면 만들지 않고 실패한다.
"""
import glob, json, os, re, shutil, sys

PRIVATE = re.compile(r'"(private_artifact|artifacts|provenance)"\s*:|/local_datasets/|/data/[A-Za-z0-9_]+/|[A-Za-z]:\\\\')


def _with_final_test(raw, folder):
    """⑥ 결정 화면용: 보민이 만든 최종 test 요약표(3시드)를 읽어 D.final 로 넣는다. 파일이 없으면 그대로 둔다."""
    import csv
    final = {}
    for split in ("ext_test", "test_full"):
        path = os.path.join(folder, f"summary_{split}_3seeds.csv")
        if not os.path.exists(path):
            continue
        rows = []
        for r in csv.DictReader(open(path, encoding="utf-8")):
            rows.append({"method": r["method"], "protocol": r["protocol"], "seeds": r["seeds"],
                         "rare": float(r["mean_rare_recall"]), "nonrare": float(r["mean_non_rare_macro_f1"]),
                         "cls": {k[len("rare_recall_"):]: float(v) for k, v in r.items() if k.startswith("rare_recall_")}})
        final[split] = rows
    if not final:
        return raw
    d = json.loads(raw)
    if not isinstance(d, dict):
        return raw
    d["final"] = final
    return json.dumps(d, ensure_ascii=False)


def _with_setup(raw, cfgdir):
    """⑥ 결정 화면 위쪽 "최종 설정"용: 최종 후보(BS + 색 증강)의 프로토콜 값을 configs/ 에서 읽어 D.setup 으로 넣는다. 없으면 그대로 둔다."""
    def load(name):
        path = os.path.join(cfgdir, name)
        return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None
    strong, light = load("protocol_p2_cos_sj_strong.json"), load("protocol_p2_cos_sj_light.json")
    if not strong:
        return raw
    d = json.loads(raw)
    if not isinstance(d, dict):
        return raw
    st, a = strong["augment"]["stain"], strong["augment"]
    d["setup"] = dict(
        protocol_id=strong["protocol_id"], arch=strong["model"]["arch"], pretrained=strong["model"]["pretrained"],
        head=strong["model"]["head"], logit_scale=strong["model"]["logit_scale"],
        opt=strong["optimizer"]["name"], lr=strong["optimizer"]["lr"], wd=strong["optimizer"]["weight_decay"],
        batch_size=strong["batch_size"], total_updates=strong["budget"]["total_updates"],
        sched=strong["schedule"]["name"], warmup=strong["schedule"].get("warmup_updates"),
        hflip=a["hflip"], vflip=a["vflip"], rot90=a["rot90"],
        stain=dict(sigma=st["sigma"], bias=st["bias"], p=st["p"], method=st["method"],
                   light_sigma=(light["augment"]["stain"]["sigma"] if light else None)),
        bs=dict(tau=1.0))  # tau=1.0은 code/v2/losses.py 의 balanced_softmax 고정값
    return json.dumps(d, ensure_ascii=False)


def _with_strmus(raw, folder):
    """⑤ 오분류 방향 아래 "STR·MUS 분석"용: reports/hyeona/str_mus 의 색 통계와 t-SNE 좌표를 D.strmus 로 넣는다. 없으면 그대로 둔다."""
    cpath = os.path.join(folder, "color_stats.json")
    files = sorted(glob.glob(os.path.join(folder, "tsne_*.json")))
    if not os.path.exists(cpath) or not files:
        return raw
    d = json.loads(raw)
    if not isinstance(d, dict):
        return raw
    keep = ("method", "protocol", "cond", "seed", "rare_class", "xy", "y", "p", "confusion")
    d["strmus"] = dict(color=json.load(open(cpath, encoding="utf-8")),
                       tsne=[{k: v[k] for k in keep} for v in (json.load(open(f, encoding="utf-8")) for f in files)])
    spath = os.path.join(folder, "shift_summary.json")  # 색 변화 평가(있으면)
    if os.path.exists(spath):
        sh = json.load(open(spath, encoding="utf-8"))
        d["strmus"]["shift"] = dict(split=sh.get("split"), sigmas=sh.get("sigmas"), rows=sh.get("rows"))
    return json.dumps(d, ensure_ascii=False)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    runs_path, out_path = sys.argv[1], sys.argv[2]
    tpl = open(os.path.join(here, "dash_template.html"), encoding="utf-8").read()
    raw = open(runs_path, encoding="utf-8").read()
    hit = PRIVATE.search(raw)
    if hit:
        sys.exit(f"공개 대시보드에 넣으면 안 되는 내용이 있음: {hit.group(0)!r} (tools/collect.py 출력 확인)")
    raw = _with_final_test(raw, os.path.join(here, "..", "reports", "bomin", "final_test"))
    raw = _with_setup(raw, os.path.join(here, "..", "configs"))
    raw = _with_strmus(raw, os.path.join(here, "..", "reports", "hyeona", "str_mus"))
    data = raw.replace("</", "<\\/")  # </script> 방지
    cut = tpl.index("</style>") + len("</style>")
    head, body = tpl[:cut], tpl[cut:]
    page = ("<!doctype html>\n<html lang=\"ko\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
            "<style>[hidden]{display:none!important}body{margin:0}</style>\n"
            + head + "\n</head>\n<body>\n" + body.replace("__DATA__", data) + "\n</body>\n</html>\n")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "w", encoding="utf-8").write(page)
    print("wrote", out_path)

    if len(sys.argv) > 3:  # t-SNE 좌표가 든 viz.json만 사이트에 복사
        vdir = os.path.join(os.path.dirname(out_path) or ".", "viz")
        n = 0
        for p in glob.glob(os.path.join(sys.argv[3], "**", "*viz.json"), recursive=True):
            v = json.load(open(p, encoding="utf-8"))
            if "xy" in v:
                os.makedirs(vdir, exist_ok=True)
                name = f'{v["owner"]}__{v["run_id"]}'
                if v.get("schema") == 2:  # v2는 checkpoint·후처리마다 따로 (파일명 충돌 방지)
                    name += f'__{v["checkpoint"]}_{v["postprocess"]}'
                shutil.copyfile(p, os.path.join(vdir, name + ".json"))
                n += 1
        print(f"copied {n} viz files")


if __name__ == "__main__":
    main()
