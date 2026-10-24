"""runs.json을 대시보드 HTML(site/index.html)로 만든다.
    python3 tools/build_dashboard.py runs.json site/index.html
"""
import os, sys

here = os.path.dirname(os.path.abspath(__file__))
runs_path, out_path = sys.argv[1], sys.argv[2]
tpl = open(os.path.join(here, "dash_template.html"), encoding="utf-8").read()
data = open(runs_path, encoding="utf-8").read().replace("</", "<\\/")  # </script> 방지
os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
open(out_path, "w", encoding="utf-8").write(tpl.replace("__DATA__", data))
print("wrote", out_path)
