import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
a = json.loads((d / "assets.json").read_text())
html = (d / "poster.html").read_text()
for key in ("UCF", "NSF", "FIG_OURS", "FIG_WM"):
    html = html.replace(key + "_SRC", "data:image/png;base64," + a[key])
(d / "poster_built.html").write_text(html)
print("built", len(html))
