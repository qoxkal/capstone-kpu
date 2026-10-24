"""runs.json을 대시보드 HTML(site/index.html)로 만든다.
    python3 tools/build_dashboard.py runs.json site/index.html
템플릿에는 <html>/<head>/<body>가 없으므로 여기서 문서 뼈대를 씌운다.
"""
import os, sys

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
