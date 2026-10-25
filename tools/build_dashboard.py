"""runs.json을 대시보드 HTML(site/index.html)로 만든다.
    python3 tools/build_dashboard.py runs.json site/index.html [results]
results 폴더를 주면 그 안의 t-SNE 좌표 파일(viz.json)을 site/viz/ 로 복사한다(그림 탭이 불러다 씀).
템플릿에는 <html>/<head>/<body>가 없으므로 여기서 문서 뼈대를 씌운다.
"""
import glob, json, os, shutil, sys

here = os.path.dirname(os.path.abspath(__file__))
runs_path, out_path = sys.argv[1], sys.argv[2]
tpl = open(os.path.join(here, "dash_template.html"), encoding="utf-8").read()
data = open(runs_path, encoding="utf-8").read().replace("</", "<\\/")  # </script> 방지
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
            shutil.copyfile(p, os.path.join(vdir, f'{v["owner"]}__{v["run_id"]}.json'))
            n += 1
    print(f"copied {n} viz files")
